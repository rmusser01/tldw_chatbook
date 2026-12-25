"""TASK-33621.11 AC#2: a staged image the model can't take names the image.

Live on dev (claude-haiku-4-5, a staged PNG): the composer read "Send
blocked — choose a model to continue ›", a link into the first-run setup
wizard, though a model was selected. The refusal rode the setup slot and
the strip matched the word "model" in it.

These drive the real ChatScreen, store, readiness and composer. The model
is the harness's llama.cpp ``local-model``, which the real capability tables
do not list, so the real classifier refuses the image: nothing is stubbed.
"""

from __future__ import annotations

import asyncio

import pytest
from textual.widgets import Button, Static

from Tests.UI.test_console_dictation import (
    _mounted_console as _base_mounted_console,
    _ready_host,
)
from Tests.UI.test_console_native_chat_flow import _sync_console_control_bar_now
from tldw_chatbook.Chat.attachment_core import PendingAttachment
from tldw_chatbook.Widgets.Console import ConsoleComposerBar

pytestmark = pytest.mark.bootstrap_profile

MODEL = "local-model"


async def _mounted_console(host, pilot):
    from Tests.UI.test_console_hook_review_send_freeze import _until

    console = await _base_mounted_console(host, pilot)
    assert await _until(
        lambda: (
            console._console_attach_reconciled
            and not console._console_attach_reconcile_running
        ),
        15,
    )
    return console


def _image() -> PendingAttachment:
    return PendingAttachment(
        file_path="/tmp/leaf.png",
        display_name="leaf.png",
        file_type="image",
        insert_mode="attachment",
        data=b"\x89PNG-bytes",
        mime_type="image/png",
        original_size=116,
        processed_size=116,
    )


async def _synced_strip(console, composer, expected: str) -> Static:
    """Sync the control bar; wait until the Send strip reads `expected`, laid out.

    TASK-42629: the direct sync defers to the coalesced control-bar replay
    (it returned False in every probe run), so one pause read an empty strip
    whenever the replay landed later, as it did on loaded runners. The strip
    can pass through a narrower, cut render first, so wait until the final
    copy is the painted one.
    """
    from textual.geometry import Region

    strip = composer.query_one("#console-send-disabled-reason", Static)

    def painted() -> str:
        region = Region(0, 0, strip.region.width, strip.region.height)
        return "".join(line.text for line in strip.render_lines(region)).strip()

    # Share the painted-readiness budget with the checked render.
    budget = asyncio.timeout(10)
    try:
        async with budget:
            await _sync_console_control_bar_now(console)
            settled = await _until(
                lambda: strip.content.plain == expected and painted() == expected, 10
            )
    except TimeoutError:
        if not budget.expired():
            raise
        settled = False
    assert settled, (
        f"Send strip never painted {expected!r}: {strip.content.plain!r}, "
        f"painted {painted()!r}"
    )
    return strip


@pytest.mark.asyncio
async def test_a_staged_image_the_model_cannot_take_names_the_image_not_setup():
    _app, host = _ready_host()
    async with host.run_test(size=(235, 52)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        session_id = store.ensure_session().id
        composer.load_draft("what colour is this leaf?")
        assert store.add_pending_attachment(session_id, _image())
        strip = await _synced_strip(
            console, composer, "Send blocked — this model can't accept images"
        )

        # A model IS selected: readiness is ready; only the image blocks.
        assert console._console_setup_blocked_reason() == ""
        verbatim = console._console_attachment_blocked_reason()
        assert verbatim.startswith(
            f"Console send blocked: {MODEL} can't accept images."
        )

        assert strip.content.plain == "Send blocked — this model can't accept images"
        assert "choose a model" not in strip.content.plain
        assert "run_setup_wizard" not in strip.content.markup
        assert not composer.has_class("console-composer-setup-blocked")
        send = composer.query_one("#console-send-message", Button)
        assert send.disabled
        assert send.tooltip == verbatim


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [160, 235])
async def test_long_model_image_strip_keeps_the_limitation_visible(
    width, record_property
):
    import json
    from rich.cells import cell_len
    from textual.geometry import Region

    long_model = "org/very-long-selected-nonvision-model:Q4_K_M/" + "catalog-id-" * 8
    _app, host = _ready_host()
    _configure_native_ready_console(_app, model=long_model)
    async with host.run_test(size=(width, 52)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        session_id = store.ensure_session().id
        composer.load_draft("what colour is this leaf?")
        image = _image()
        assert store.add_pending_attachment(session_id, image)
        strip = await _synced_strip(
            console, composer, "Send blocked — this model can't accept images"
        )
        assert console._console_setup_blocked_reason() == ""
        assert long_model in console._console_attachment_blocked_reason()
        send = composer.query_one("#console-send-message", Button)
        assert strip.content.plain == "Send blocked — this model can't accept images"
        painted = "".join(
            line.text
            for line in strip.render_lines(
                Region(0, 0, strip.region.width, strip.region.height)
            )
        ).strip()
        assert painted == strip.content.plain
        assert (
            "…" not in strip.content.plain
            and "run_setup_wizard" not in strip.content.markup
        )
        assert not composer.has_class("console-composer-setup-blocked")
        assert send.disabled and long_model in send.tooltip
        measurements = []
        for resized in (110, 80):
            await pilot.resize_terminal(resized, 30)
            await pilot.pause()
            assert composer.draft_text() == "what colour is this leaf?"
            assert store.pending_attachments(session_id) == [image]
            assert long_model in send.tooltip
            measurements.append(
                {
                    "app": resized,
                    "row": composer.query_one(
                        "#console-composer-expanded"
                    ).content_region.width,
                    "draft": composer.query_one(
                        "#console-command-visible-text"
                    ).region.width,
                    "draft_content": composer.query_one(
                        "#console-command-visible-text"
                    ).content_region.width,
                    "draft_displayed": bool(
                        composer.query_one("#console-command-visible-text").display
                    ),
                    "draft_in_row": composer.query_one(
                        "#console-composer-expanded"
                    ).region.contains_region(
                        composer.query_one("#console-command-visible-text").region
                    ),
                    "strip": strip.region.width,
                    "content": strip.content_region.width,
                    "cap": composer._send_reason_width_cap(),
                    "display": bool(strip.display),
                    "painted": "".join(
                        line.text
                        for line in strip.render_lines(
                            Region(0, 0, strip.region.width, strip.region.height)
                        )
                    ).strip()
                    if strip.display
                    else "",
                }
            )
            if strip.display:
                painted = "".join(
                    line.text
                    for line in strip.render_lines(
                        Region(0, 0, strip.region.width, strip.region.height)
                    )
                ).strip()
                assert cell_len(painted) <= strip.region.width
                assert strip.region.width <= composer._send_reason_width_cap()
                if cell_len(strip.content.plain) > strip.content_region.width:
                    assert "…" in painted
            else:
                assert composer._send_reason_width_cap() == 0
        record_property("pr3330_geometry", json.dumps(measurements))
        for measured in measurements:
            assert measured["draft_displayed"] and measured["draft_in_row"], (
                measurements
            )


# --- Review of TASK-33621.11: the code rides beside the sentence -----------

import copy  # noqa: E402

from Tests.UI.app_factory import attach_chachanotes_db  # noqa: E402
from Tests.UI.test_console_hook_review_send_freeze import _until  # noqa: E402
from Tests.UI.test_console_native_chat_flow import (  # noqa: E402
    _configure_native_ready_console,
)
from Tests.UI.test_destination_shells import _build_test_app  # noqa: E402
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (  # noqa: E402
    ConsoleHarness,
)
from tldw_chatbook.Chat.citation_evidence_models import (  # noqa: E402
    EvidenceBundle,
    EvidenceReference,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole  # noqa: E402
from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkLaunch  # noqa: E402
from tldw_chatbook.Chat.console_session_settings import (  # noqa: E402
    ConsoleSessionSettings,
)

#: The refused Enter's row for an OpenAI session with no key (the setup
#: sentence, which stands in for the gate's own "Console send blocked: ...").
NO_KEY_ROW = "Add API key in Settings > Providers & Models before sending."


def _system_rows(store, session_id) -> list:
    return [
        message
        for message in store.messages_for_session(session_id)
        if message.role is ConsoleMessageRole.SYSTEM
    ]


async def _refused_enter(console, composer, pilot) -> None:
    send = composer.query_one("#console-send-message", Button)
    await console.handle_console_send_message(Button.Pressed(send))
    await pilot.pause(0.1)


def _openai_without_a_key(store, session_id) -> None:
    store.replace_session_settings(
        session_id,
        ConsoleSessionSettings(provider="openai", model="gpt-4.1-2025-04-14"),
    )


@pytest.mark.asyncio
async def test_a_refused_enter_writes_plain_sentences_the_context_view_can_copy(
    monkeypatch,
):
    """A coded blocker never reaches the transcript as anything but a str.

    The first cut made the blocker a ``str`` subclass whose ``__new__``
    required a keyword-only code, so ``copy.deepcopy`` raised TypeError on
    it. A refused Enter wrote it as a System row's content, and the Inspect
    Context / Next Send view deep-copies every row -- so staging a PNG the
    model can't take, pressing Enter, then opening that view raised.
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    _app, host = _ready_host()
    async with host.run_test(size=(235, 52)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        session_id = store.ensure_session().id
        composer.load_draft("what colour is this leaf?")
        assert store.add_pending_attachment(session_id, _image())
        await _sync_console_control_bar_now(console)
        await pilot.pause()
        await _refused_enter(console, composer, pilot)  # the image blocks

        _openai_without_a_key(store, session_id)
        await console._sync_native_console_chat_ui()
        composer.load_draft("and this one?")  # a new press, not a repeat
        await _refused_enter(console, composer, pilot)  # setup blocks

        rows = _system_rows(store, session_id)
        assert [row.content[:40] for row in rows] == [
            f"Console send blocked: {MODEL} can't accept images."[:40],
            NO_KEY_ROW[:40],
        ]
        # What the Inspect Context / Next Send view does to every row.
        copy.deepcopy(store.messages_for_session(session_id))
        controller = console._ensure_console_chat_controller()
        snapshot = await controller.build_context_snapshot("", session_id=session_id)
        assert snapshot is not None
        assert [type(row.content) for row in rows] == [str, str]
        assert rows[1].content == NO_KEY_ROW
        assert composer.draft_text() == "and this one?"


@pytest.mark.asyncio
async def test_a_refused_enter_names_the_blocker_the_gate_stopped_on(monkeypatch):
    """TASK-38331, folded in at review: the row follows the gate's code.

    The send gate stops on missing Library evidence before provider setup.
    prompt_queue let the setup sentence stand in for the gate's unless the
    gate's sentence began "Console send blocked: Library Search/RAG" -- a
    prefix the evidence copy has not had since it was renamed "Library
    search", so a provider gap hid the evidence blocker the gate stopped on.
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = _build_test_app()
    _configure_native_ready_console(app)
    attach_chachanotes_db(app)
    host = ConsoleHarness(app)
    blocked = EvidenceReference(
        evidence_id="S1",
        source_id="media-1",
        source_type="media",
        title="Source 1",
        snippet="Body 1",
        authority_label="local",
        status="blocked",
        source_owner="local",
        score=None,
        metadata={},
    )
    bundle = EvidenceBundle(
        bundle_id="bundle-blocked",
        query="question",
        source="Library Search/RAG",
        references=(blocked,),
    )
    launch = ConsoleLiveWorkLaunch.from_values(
        source="Library Search/RAG",
        title="Library Search/RAG retrieval",
        payload={"query": "question", "evidence_bundle": bundle.to_payload()},
        status="staged",
    )
    async with host.run_test(size=(235, 52)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        session_id = store.ensure_session().id
        _openai_without_a_key(store, session_id)
        console._retrieval._stage_console_library_rag_launch(launch)
        await console._sync_native_console_chat_ui()
        assert console._console_setup_blocked_reason() == NO_KEY_ROW
        composer.load_draft("answer from the staged evidence")
        await _refused_enter(console, composer, pilot)

        rows = _system_rows(store, session_id)
        assert [row.content for row in rows] == [
            "Console send blocked: Library search has no available evidence. "
            "Review source authority before sending."
        ]


@pytest.mark.asyncio
async def test_a_full_context_strip_names_its_fix_and_never_links_setup(monkeypatch):
    """TASK-34100.2 review v5r2 G2C-R3-2: the capacity strip is not a setup link.

    A model whose reply reservation fills its context window reads 'Send
    blocked — fix model limits to continue'. The composer made every blocker
    but an image refusal a link into the first-run wizard, so this strip
    opened setup, where no model limit is set. The fix lives in Chat settings
    (the header's and the switcher's Fix model limits open Max tokens), so
    the strip names it and never links setup; since review v5r4 (G2C-R4-3)
    it links Chat settings instead (the click is the next test). Real
    readiness: an OpenAI key in the environment and gpt-4o, whose 128k
    catalog window the session's reply maximum fills.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-strip-capacity")
    _app, host = _ready_host()
    async with host.run_test(size=(235, 52)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        session_id = store.ensure_session().id
        store.replace_session_settings(
            session_id,
            ConsoleSessionSettings(
                provider="openai", model="gpt-4o", max_tokens=128_000
            ),
        )
        await console._sync_native_console_chat_ui()
        composer.load_draft("hello")
        strip = await _synced_strip(
            console, composer, "Send blocked — fix model limits to continue ›"
        )

        assert console._console_composer_send_blocker().code == "model_limits"
        assert strip.content.plain == "Send blocked — fix model limits to continue ›"
        assert "run_setup_wizard" not in strip.content.markup
        assert "@click=fix_model_limits" in strip.content.markup
        assert not composer.has_class("console-composer-setup-blocked")
        assert composer.has_class("console-composer-limits-blocked")
        assert composer.query_one("#console-send-message", Button).disabled


@pytest.mark.asyncio
async def test_clicking_the_full_context_strip_opens_chat_settings_on_max_tokens(
    monkeypatch,
):
    """TASK-34100.2 review v5r4 (G2C-R4-3, LV3-1): the strip is a way out.

    After G2C-R3-2 the capacity strip stopped linking setup and became plain
    text that did nothing (live r3-fresh/11, v3-hand/22). TASK-21145 ruled
    that a Send blocker carries its own way out, so a click now does what
    the transcript's **Fix model limits** does: the screen's provider
    recovery opens Chat settings with the cursor in Max tokens. It never
    opens the setup wizard (spied here: the harness has no such action).
    Same real readiness as above.
    """
    from tldw_chatbook.Widgets.Console.console_settings_modal import (
        ConsoleSettingsModal,
    )

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-strip-capacity")
    _app, host = _ready_host()
    wizard_runs: list[bool] = []
    monkeypatch.setattr(
        type(host),
        "action_run_setup_wizard",
        lambda self: wizard_runs.append(True),
        raising=False,
    )
    async with host.run_test(size=(235, 52)) as pilot:
        console = await _mounted_console(host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        session_id = store.ensure_session().id
        store.replace_session_settings(
            session_id,
            ConsoleSessionSettings(
                provider="openai", model="gpt-4o", max_tokens=128_000
            ),
        )
        await console._sync_native_console_chat_ui()
        composer.load_draft("hello")
        strip = await _synced_strip(
            console, composer, "Send blocked — fix model limits to continue ›"
        )
        assert strip.content.plain.startswith(
            "Send blocked — fix model limits to continue"
        )

        # Inside the text, past the strip's one-cell padding.
        await pilot.click(strip, offset=(4, 0))
        opened = await _until(
            lambda: (
                isinstance(host.screen, ConsoleSettingsModal)
                and getattr(host.focused, "id", None) == "console-settings-max-tokens"
            ),
            10,
        )
        focused_id = getattr(host.focused, "id", None)
        top = type(host.screen).__name__

    assert wizard_runs == []
    assert opened, f"top screen {top}, focus {focused_id}"


@pytest.mark.parametrize("failure", ["missing", "unreadable"])
async def test_a_mixin_refusal_on_the_received_route_reads_as_copy(
    tmp_path, monkeypatch, failure
):
    """TASK-42657: the received route said nothing when it refused a mix-in.

    ADR-286 rule 11 asks for a visible failure, as the ordinary route gives
    (TASK-42655). The Send is pressed after the emergency-stop arrival read,
    so the received route takes it; the mix-in's record is gone, or reading
    it raises. Nothing is sent or saved and the draft stays.
    """
    from Tests.UI.test_console_blocked_send_recovery import (
        _mounted_console as _trace_console,
        _until as _pilot_until,
    )
    from Tests.UI.test_console_provider_error_copy import (
        answer_http,
        real_provider_adapter,
    )
    from Tests.UI.test_console_trace_recovery_after_provider_error import (
        DRAFT,
        _notices,
        _nothing_was_sent_or_saved,
        _press_send,
        _received_send_held,
        select_a_mixin,
    )

    async with _trace_console(tmp_path, monkeypatch, (160, 52)) as h:
        scope, _ = select_a_mixin(h, monkeypatch)
        await h.pilot.pause(0.3)
        if failure == "missing":
            scope.records.clear()
        else:

            async def unreadable(**_kwargs):
                raise OSError("fixture: the Library could not be read")

            monkeypatch.setattr(scope, "read_mixin_records", unreadable)
        real_provider_adapter(h, monkeypatch)
        posts: list[str] = []
        answer_http(monkeypatch, [200], posts)
        notices = _notices(h, monkeypatch)
        runtime = h.console._console_runtime()
        received: list[object] = []
        accept = runtime.accept_received_intent
        monkeypatch.setattr(
            runtime,
            "accept_received_intent",
            lambda *args, **kwargs: received.append(args) or accept(*args, **kwargs),
        )
        await _pilot_until(
            h.pilot,
            lambda: not _received_send_held(h),
            timeout=30.0,
            what="the emergency-stop arrival read did not land",
        )
        await _press_send(h, DRAFT)
        await _pilot_until(
            h.pilot,
            lambda: not runtime.has_custodied_turns(h.session.id),
            timeout=30.0,
            what="the refused Send kept its custody",
        )
        await h.pilot.pause(0.3)

        assert len(received) == 1  # the received route took the Send
        assert "Mix-ins unavailable; draft kept." in notices, notices
        assert not any("mixin_" in notice for notice in notices), notices
        assert h.console._console_composer_or_none().draft_text() == DRAFT
        _nothing_was_sent_or_saved(h, posts)


async def test_a_mixin_source_the_received_route_cannot_check_reads_as_copy(
    tmp_path, monkeypatch
):
    """TASK-42657 AC#2: ``accept_received_intent`` refuses a mix-in whose source
    identity cannot be read (``mixin_source_unavailable``). The Send answered
    "Draft or chat changed; Send again.", which asks for a retry that cannot
    help; it says the mix-ins are unavailable, as the ordinary route does."""
    from Tests.UI.test_console_blocked_send_recovery import (
        _mounted_console as _trace_console,
        _until as _pilot_until,
    )
    from Tests.UI.test_console_provider_error_copy import (
        answer_http,
        real_provider_adapter,
    )
    from Tests.UI.test_console_trace_recovery_after_provider_error import (
        DRAFT,
        _notices,
        _nothing_was_sent_or_saved,
        _press_send,
        _received_send_held,
        select_a_mixin,
    )

    async with _trace_console(tmp_path, monkeypatch, (160, 52)) as h:
        scope, _ = select_a_mixin(h, monkeypatch)
        await h.pilot.pause(0.3)
        real_provider_adapter(h, monkeypatch)
        posts: list[str] = []
        answer_http(monkeypatch, [200], posts)
        notices = _notices(h, monkeypatch)
        runtime = h.console._console_runtime()
        received: list[object] = []
        accept = runtime.accept_received_intent
        monkeypatch.setattr(
            runtime,
            "accept_received_intent",
            lambda *args, **kwargs: received.append(args) or accept(*args, **kwargs),
        )
        await _pilot_until(
            h.pilot,
            lambda: not _received_send_held(h),
            timeout=30.0,
            what="the emergency-stop arrival read did not land",
        )

        def unavailable(*, mode):
            raise OSError("fixture: the prompt source is offline")

        monkeypatch.setattr(scope, "mixin_source_identity", unavailable)
        await _press_send(h, DRAFT)
        await h.pilot.pause(0.5)

        assert len(received) == 1  # the received route took the Send
        assert "Mix-ins unavailable; draft kept." in notices, notices
        assert "Draft or chat changed; Send again." not in notices, notices
        assert h.console._console_composer_or_none().draft_text() == DRAFT
        _nothing_was_sent_or_saved(h, posts)


@pytest.mark.parametrize(
    ("error", "code", "retry"),
    [
        # accept_received_intent, and the capture's source check.
        ("MixinSnapshotUnavailableError", "mixin_source_unavailable", False),
        # The received route's own check of the pressed preferences.
        ("MixinSnapshotUnavailableError", "mixin_preferences_unavailable", False),
        ("MixinPreferenceConflictError", "mixin_preferences_unavailable", False),
        ("MixinSnapshotUnavailableError", "mixin_snapshot_unavailable", False),
        ("MixinSourceChangedError", "mixin_source_changed", False),
        ("MixinPreferenceConflictError", "mixin_preference_conflict", True),
        ("MixinSourceChangedError", "mixin_session_changed", True),
    ],
)
def test_every_received_route_mixin_refusal_reads_as_copy(error, code, retry):
    """TASK-42657 AC#2: each code the received route raises reads as copy, and
    asks for another try only when one can succeed."""
    from tldw_chatbook.Chat import console_prompt_mixin_models as models

    copy = models.mixin_refusal_copy(getattr(models, error)(code))

    assert copy and "mixin_" not in copy and "draft" in copy.lower()
    # A changed source needs the user's choice first ("Choose its mix-in again").
    assert ("try again" in copy or "send again" in copy) is retry, copy
    assert models.mixin_refusal_copy(ValueError(code)) is None


def _hooks_change_while_reviewed(monkeypatch):
    """The hook review answers ready, but the re-read is still not ready."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat import console_received_dispatch as received
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    read = received.run_preparation_read

    async def not_ready(callback, *args, **kwargs):
        if getattr(callback, "__name__", "") == "snapshot":
            return SimpleNamespace(ready=False)
        return await read(callback, *args, **kwargs)

    async def answered(self, *args, **kwargs):
        return SimpleNamespace(kind="ready")

    monkeypatch.setattr(received, "run_preparation_read", not_ready)
    monkeypatch.setattr(ConsoleRuntime, "request_initial_hook_review", answered)


def _owner_changes_after_the_mixins(monkeypatch):
    """``require_received_source`` refuses after the mix-in capture."""
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.Chat import console_received_dispatch as received

    check, calls = received.require_received_source, []

    def changed(*args, **kwargs):
        calls.append(True)
        if len(calls) == 2:
            raise RecoveryRequired("console_snapshot_owner_changed")
        return check(*args, **kwargs)

    monkeypatch.setattr(received, "require_received_source", changed)


def _configuration_refused(h, monkeypatch):
    async def refused(*_args, **_kwargs):
        raise ValueError("Turn configuration belongs to another session.")

    monkeypatch.setattr(h.controller, "capture_turn_configuration_snapshot", refused)


@pytest.mark.parametrize(
    ("refusal", "copy"),
    [
        ("hooks-changed", "Hooks changed; Send again."),
        (
            "owner-changed",
            "Chat or settings changed while preparing Send. Your draft was kept; "
            "send again.",
        ),
        ("configuration", "Turn configuration belongs to another session."),
    ],
)
async def test_every_received_route_refusal_before_promotion_says_why(
    tmp_path, monkeypatch, refusal, copy
):
    """TASK-33621.230: a received-route Send refused before its turn has a
    request showed nothing, whatever the refusal (TASK-42657 covered the
    mix-ins). Each now shows the copy the ordinary route shows for it, and
    nothing is sent or saved."""
    from Tests.UI.test_console_blocked_send_recovery import (
        _mounted_console as _trace_console,
        _until as _pilot_until,
    )
    from Tests.UI.test_console_provider_error_copy import (
        answer_http,
        real_provider_adapter,
    )
    from Tests.UI.test_console_trace_recovery_after_provider_error import (
        DRAFT,
        _notices,
        _nothing_was_sent_or_saved,
        _press_send,
        _received_send_held,
    )

    async with _trace_console(tmp_path, monkeypatch, (160, 52)) as h:
        real_provider_adapter(h, monkeypatch)
        posts: list[str] = []
        answer_http(monkeypatch, [200], posts)
        notices = _notices(h, monkeypatch)
        runtime = h.console._console_runtime()
        received: list[object] = []
        accept = runtime.accept_received_intent
        monkeypatch.setattr(
            runtime,
            "accept_received_intent",
            lambda *args, **kwargs: received.append(args) or accept(*args, **kwargs),
        )
        await _pilot_until(
            h.pilot,
            lambda: not _received_send_held(h),
            timeout=30.0,
            what="the emergency-stop arrival read did not land",
        )
        if refusal == "hooks-changed":
            _hooks_change_while_reviewed(monkeypatch)
        elif refusal == "owner-changed":
            _owner_changes_after_the_mixins(monkeypatch)
        else:
            _configuration_refused(h, monkeypatch)
        await _press_send(h, DRAFT)
        await _pilot_until(
            h.pilot,
            lambda: not runtime.has_custodied_turns(h.session.id),
            timeout=30.0,
            what="the refused Send kept its custody",
        )
        await h.pilot.pause(0.3)

        assert len(received) == 1  # the received route took the Send
        assert notices == [copy], notices
        assert h.console._console_composer_or_none().draft_text() == DRAFT
        _nothing_was_sent_or_saved(h, posts)


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        ("attachment", []),  # its SYSTEM row says it already
        ("hooks", [("chat", "Hooks changed; Send again.")]),
        ("promoted", []),  # the custodied turn's own recovery shows it
    ],
)
async def test_a_received_refusal_is_shown_once(monkeypatch, error, shown):
    """TASK-33621.230: no second notice for the attachment refusal, and none
    for a refusal after the turn has a request."""
    from types import SimpleNamespace

    from tldw_chatbook.Chat import console_received_dispatch as received

    async def refuse(_runtime, record, _source):
        if error == "promoted":
            record.request = object()
        raise RuntimeError(
            received.ATTACHMENT_REFUSAL_COPY
            if error == "attachment"
            else "Hooks changed; Send again."
        )

    monkeypatch.setattr(received, "_run_received_intent_bound", refuse)
    projected: list[tuple[str, str]] = []
    view = SimpleNamespace(
        _project_console_received_finished=lambda *args: projected.append(args)
    )
    record = SimpleNamespace(received_claim=None, request=None, session_id="chat")

    with pytest.raises(RuntimeError):
        await received.run_received_intent(SimpleNamespace(view=view), record, None)

    assert projected == shown


@pytest.mark.parametrize(
    ("refusal", "copy"),
    [
        ("stale", "The prompt queue changed. Review it and try again."),
        ("full", "Queue full (10/10). Manage or remove an item."),
    ],
)
async def test_a_queue_refusal_on_the_received_route_reads_as_the_ordinary_routes(
    tmp_path, monkeypatch, refusal, copy
):
    """TASK-33621.230 review B2-I1: a Send queued behind a running turn on the
    received route, refused by the queue, read "Prompt queue admission
    refused." The registry gives no detail for these statuses; both routes
    now say what the ordinary route says. ``stale``: another prompt joins the
    queue while the Send prepares. ``full``: the queue is already full."""
    import threading

    from Tests.UI.test_console_blocked_send_recovery import (
        _mounted_console as _trace_console,
        _until as _pilot_until,
    )
    from Tests.UI.test_console_provider_error_copy import (
        answer_http,
        real_provider_adapter,
    )
    from Tests.UI.test_console_trace_recovery_after_provider_error import (
        DRAFT,
        _notices,
        _press_send,
        _received_send_held,
        record_bodies,
    )
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
    from tldw_chatbook.Chat.console_prompt_queue import MAX_CONSOLE_QUEUE_ENTRIES

    async with _trace_console(tmp_path, monkeypatch, (160, 52)) as h:
        real_provider_adapter(h, monkeypatch)
        posts: list[str] = []
        answer_http(monkeypatch, [200], posts)
        release = threading.Event()
        bodies = record_bodies(monkeypatch, hold=release)
        notices = _notices(h, monkeypatch)
        runtime = h.console._console_runtime()
        received: list[object] = []
        accept = runtime.accept_received_intent
        monkeypatch.setattr(
            runtime,
            "accept_received_intent",
            lambda *args, **kwargs: received.append(args) or accept(*args, **kwargs),
        )
        await _pilot_until(
            h.pilot,
            lambda: not _received_send_held(h),
            timeout=30.0,
            what="the emergency-stop arrival read did not land",
        )
        registry = h.controller.prompt_queue_registry
        session = h.session.id

        def join(count: int) -> None:
            for index in range(count):
                joined = registry.admit(
                    session,
                    text=f"Queued {index}",
                    expected_revision=registry.snapshot(session).revision,
                )
                assert joined.applied, joined

        try:
            await _press_send(h, DRAFT)
            await _pilot_until(
                h.pilot, lambda: len(bodies) == 1, timeout=30.0,
                what="the first send did not reach the provider",
            )
            # The provider can receive the first request while the composer
            # still shows Preparing. A press then takes the ordinary route.
            composer = h.console._console_composer_or_none()
            await _pilot_until(
                h.pilot,
                lambda: composer._send_label == "Queue" and not composer._send_blocked,
                timeout=30.0,
                what="Send did not become Queue while the first turn ran",
            )
            if refusal == "full":
                join(MAX_CONSOLE_QUEUE_ENTRIES)
            else:
                queue = ConsoleChatController.queue_prompt

                async def joined_meanwhile(self, session_id, **kwargs):
                    join(1)
                    return await queue(self, session_id, **kwargs)

                monkeypatch.setattr(ConsoleChatController, "queue_prompt", joined_meanwhile)
            before = registry.snapshot(session).total_count
            notices.clear()
            await _press_send(h, "Name another color")
            await _pilot_until(
                h.pilot,
                lambda: bool(notices),
                timeout=30.0,
                what="the refused Send showed nothing",
            )
        finally:
            release.set()

        assert len(received) == 2  # the received route took both Sends
        assert notices == [copy], notices
        assert registry.snapshot(session).total_count == before + (refusal == "stale")
        assert h.console._console_composer_or_none().draft_text() == "Name another color"


#: Modules a Send's preparation runs, on either route, whose ``RecoveryRequired``
#: codes can reach its notice (TASK-33621.230 review B2-m2).
_PREPARATION_MODULES = (
    "tldw_chatbook/Chat/console_received_dispatch.py",
    "tldw_chatbook/Chat/console_configuration_preparation.py",
    "tldw_chatbook/Chat/console_configuration_capture.py",
    "tldw_chatbook/Chat/console_received_intent.py",
    "tldw_chatbook/Chat/console_received_turn.py",
    "tldw_chatbook/Chat/console_turn_context.py",
    "tldw_chatbook/Chat/console_prompt_mixin_service.py",
    "tldw_chatbook/Chat/console_hook_preparation.py",
    "tldw_chatbook/Chat/console_preparation_reads.py",
    "tldw_chatbook/UI/Console_Modules/wiring.py",
    "tldw_chatbook/UI/Console_Modules/prompt_queue.py",
    # The readers the preparation calls: hook permissions and the stores.
    "tldw_chatbook/Agents/hook_permissions.py",
    "tldw_chatbook/DB/private_sqlite.py",
)


def _recovery_codes() -> set[str]:
    """Every literal ``RecoveryRequired("...")`` code in those modules."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    codes: set[str] = set()
    for path in _PREPARATION_MODULES:
        for node in ast.walk(ast.parse((root / path).read_text(encoding="utf-8"))):
            name = getattr(node, "func", None)
            if (
                isinstance(node, ast.Call)
                and getattr(name, "id", getattr(name, "attr", None))
                == "RecoveryRequired"
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                codes.add(node.args[0].value)
    return codes


def test_every_recovery_code_a_send_can_raise_reads_as_copy():
    """TASK-33621.230 review B2-m2: ``console_capture_source_not_ready`` and
    every other recovery code the preparation raises reached a notice raw.
    Each has copy (the codes are read from the source, so a new one fails
    here), none shows a code, and an unknown one falls back to copy too."""
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
    from tldw_chatbook.Chat import console_received_dispatch as received

    codes = _recovery_codes()
    assert {"console_capture_source_not_ready", "storage_locally_paused"} <= codes
    assert codes <= set(received._RECOVERY_REFUSAL_COPY), sorted(
        codes - set(received._RECOVERY_REFUSAL_COPY)
    )
    # Only these can succeed on another try; the rest must not promise one.
    retry = {
        "console_snapshot_owner_changed",
        "console_capture_source_not_ready",
        "storage_locally_paused",
    }
    for code in (*codes, "a_code_nobody_raises"):
        copy = received.preparation_refusal_copy(RecoveryRequired(code))
        assert copy and "_" not in copy and "draft was kept" in copy, (code, copy)
        assert ("send again" in copy) is (code in retry), (code, copy)
