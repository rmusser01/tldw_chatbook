"""Read-only maintenance refusal over installed in-memory editor owners."""

from types import SimpleNamespace

import pytest
from textual import events
from textual.screen import ModalScreen, Screen
from textual.widgets import Checkbox, Input, Static, TextArea

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.private_profile import private_profile_test
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.UI.Screens.stts_screen import STTSScreen
from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
    LibraryFileNotesWorkspace,
)
from tldw_chatbook.Widgets.Library.library_note_work_pane import LibraryNoteWorkPane
from tldw_chatbook.Widgets.Library.library_notes_canvas import LibraryNotesCanvas


def test_unknown_owner_refuses_without_invoking_dirty_method():
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors

    class Unknown:
        def is_dirty(self):
            raise AssertionError("unqualified owner executed")

    result = probe_unsaved_editors(editors=(Unknown(),))
    assert result[0].reason == "unknown-editor-state"


@pytest.mark.parametrize("draft", ["", "unsaved", "   "])
def test_actual_console_store_draft_is_preserved(draft):
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    runtime = ConsoleRuntime(SimpleNamespace())
    store = ConsoleChatStore()
    session = store.create_session()
    store.set_session_draft(session.id, draft)
    runtime.set_chat_store(store)
    before = vars(session).copy()
    result = probe_unsaved_editors(console_runtime=runtime)
    assert bool(result) == bool(draft)
    assert vars(session) == before


def test_uninitialized_console_runtime_remains_uninitialized():
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    runtime = ConsoleRuntime(SimpleNamespace())
    assert probe_unsaved_editors(console_runtime=runtime) == ()
    assert runtime.chat_store is None


def test_actual_console_attachment_is_preserved():
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.Chat.attachment_core import PendingAttachment
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    runtime = ConsoleRuntime(SimpleNamespace())
    store = ConsoleChatStore()
    session = store.create_session()
    attachment = PendingAttachment(
        "/synthetic", "attachment", "image", "attachment", data=b"private"
    )
    session.pending_attachments.append(attachment)
    runtime.set_chat_store(store)
    assert (
        probe_unsaved_editors(console_runtime=runtime)[0].reason
        == "needs-user-save-discard"
    )
    assert session.pending_attachments == [attachment]


@pytest.mark.parametrize("text", ["", "unprocessed change"])
def test_console_visible_control_without_session_is_preserved(text):
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.Widgets.Console.console_composer_bar import ConsoleComposerBar

    composer = ConsoleComposerBar()
    composer.load_draft(text)
    result = probe_unsaved_editors(editors=(composer,))
    assert bool(result) == bool(text)
    assert composer.draft_text() == text


@pytest.mark.parametrize("canvas_type", [LibraryNotesCanvas, LibraryNoteWorkPane])
@pytest.mark.parametrize("changed", [False, True])
def test_notes_visible_controls_can_lead_clean_snapshot(changed, canvas_type):
    from textual.widgets import Input, TextArea

    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.Library.library_notes_state import (
        DatabaseNoteDraft,
        LibraryNoteSessionSnapshot,
        NormalizedDatabaseNote,
    )
    from tldw_chatbook.Widgets.Library.library_notes_canvas import (
        LibraryNotePresentationState,
    )

    snapshot = LibraryNoteSessionSnapshot(
        NormalizedDatabaseNote("n", "title", "body", (), 1, "", ""),
        DatabaseNoteDraft("n", "title", "body", "", 0),
        1,
        0,
        False,
        False,
        False,
        0,
        "",
    )
    canvas = canvas_type(
        mode="editor", presentation_state=LibraryNotePresentationState(snapshot, "", "")
    )
    controls = {
        "#library-note-title": Input(),
        "#library-note-body": TextArea("changed" if changed else "body"),
        "#library-note-keywords": Input(""),
    }
    controls["#library-note-title"].set_reactive(Input.value, "title")
    # Real controls before delivery of their Changed message; no app/service.
    canvas.query_one = lambda selector, expected: controls[selector]
    result = probe_unsaved_editors(editors=(canvas,))
    assert bool(result) is changed
    assert canvas.presentation_state.snapshot is snapshot
    assert controls["#library-note-body"].text == ("changed" if changed else "body")


@pytest.mark.parametrize(
    "state,body,blocked",
    [("saved", "body", False), ("saved", "typed", True), ("dirty", "body", True)],
)
def test_file_notes_checks_live_body_before_changed_message(state, body, blocked):
    from textual.widgets import TextArea

    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.Notes.file_notes_service import OpenedFileNote

    owner = object.__new__(LibraryFileNotesWorkspace)
    owner._save_state = state
    owner._opened = OpenedFileNote(
        "/synthetic",
        "note.md",
        "body",
        b"",
        "hash",
        "\n",
        False,
        4,
        0,
        True,
        None,
        False,
        b"body",
        4,
        False,
    )
    owner._editor_widget = TextArea(body)
    assert bool(probe_unsaved_editors(editors=(owner,))) is blocked
    assert owner._save_state == state
    assert owner._editor_widget.text == body


@pytest.mark.parametrize(
    "state,text,answer",
    [
        ("idle", "", ()),
        ("idle", "typed", (("File Notes", "needs-user-save-discard"),)),
        ("conflict", "", (("File Notes", "needs-user-save-discard"),)),
        ("error", "", (("File Notes", "needs-user-save-discard"),)),
        ("saving", "", (("File Notes", "needs-user-save-discard"),)),
        ("paused", "", (("Editor", "unknown-editor-state"),)),
    ],
)
def test_file_notes_without_an_open_file(state, text, answer):
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors

    owner = object.__new__(LibraryFileNotesWorkspace)
    owner._save_state = state
    owner._opened = None
    owner._editor_widget = TextArea(text)
    issues = probe_unsaved_editors(editors=(owner,))
    assert tuple((i.label, i.reason) for i in issues) == answer


@pytest.mark.parametrize("busy,dirty", [(True, True), (True, False), (False, True)])
def test_library_names_a_prompt_mutation_before_a_dirty_note(busy, dirty):
    """A mutation in flight is unknown under its own label, as it was."""
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen

    screen = LibraryScreen(SimpleNamespace(app_config={}, file_notes_session_owner=None))
    screen._library_note_session = SimpleNamespace(
        snapshot=SimpleNamespace(dirty=dirty, saving=False, in_conflict=False)
    )
    screen._prompts_state.mutation_in_flight = busy
    issues = probe_unsaved_editors(editors=(screen,))
    assert [(i.label, i.reason) for i in issues] == [
        ("Library prompts", "unknown-editor-state")
        if busy
        else ("Database Notes", "needs-user-save-discard")
    ]


@pytest.mark.parametrize("where", [None, "workbench", "persona", "identity", "text"])
def test_personas_is_unsaved_or_unknown_never_clean(where, monkeypatch):
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen

    screen = object.__new__(PersonasScreen)
    monkeypatch.setattr(
        PersonasScreen,
        "state",
        SimpleNamespace(
            has_unsaved_changes={"workbench": True, "text": "yes"}.get(where, False)
        ),
        raising=False,
    )
    for name, source in (
        ("_persona_visual_has_unsaved_authoring", "persona"),
        ("_visual_identity_has_unsaved_authoring", "identity"),
    ):
        monkeypatch.setattr(PersonasScreen, name, lambda self, s=source: s == where)
    issues = probe_unsaved_editors(editors=(screen,))
    assert [(i.label, i.reason) for i in issues] == [
        {
            None: ("Personas", "unknown-editor-state"),
            "text": ("Editor", "unknown-editor-state"),
        }.get(where, ("Personas", "needs-user-save-discard"))
    ]


@pytest.mark.parametrize("location", ["clean", "visible", "transition", "pending"])
def test_console_transition_and_send_stashes_are_not_reconciled(location):
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.UI.Screens.chat_screen import _ConsolePendingSend
    from tldw_chatbook.Widgets.Console.console_composer_bar import (
        ConsoleComposerBar,
        ConsoleDraftStash,
    )

    composer = ConsoleComposerBar()
    composer.load_draft("visible draft" if location == "visible" else "")
    view = ChatScreen(SimpleNamespace(app_config={}))
    view.query = lambda kind: [composer]
    snapshot = ("session", "transition draft", 1, 0) if location == "transition" else None
    stash = ConsoleDraftStash([], "send draft", False)
    view._session._console_draft_switch_snapshot = snapshot
    view._console_pending_send = (
        _ConsolePendingSend("session", stash, object()) if location == "pending" else None
    )
    runtime = ConsoleRuntime(SimpleNamespace())
    runtime.view = view
    result = probe_unsaved_editors(console_runtime=runtime)
    if location == "clean":
        assert result == ()
    else:
        assert result[0].reason == "needs-user-save-discard"
    assert view._session._console_draft_switch_snapshot is snapshot
    assert stash.text == "send draft"
    assert composer.draft_text() == ("visible draft" if location == "visible" else "")


@pytest.mark.parametrize(
    "shape",
    [
        "no-composer",
        "two-composers",
        "subclass",
        "composer-text",
        "transition",
        "pending",
        "stash",
        "text",
    ],
)
def test_console_unknown_draft_shape_refuses_instead_of_clean(shape):
    """Each shape is unknown; ChatScreen must refuse it, never read it as clean."""
    from tldw_chatbook.Backup_Recovery.unsaved_editors import (
        UnsavedEditor,
        probe_unsaved_editors,
    )
    from tldw_chatbook.UI.Screens.chat_screen import _ConsolePendingSend
    from tldw_chatbook.Widgets.Console.console_composer_bar import (
        ConsoleComposerBar,
        ConsoleDraftStash,
    )

    class Subclass(ConsoleComposerBar):
        pass

    composer = ConsoleComposerBar()
    if shape == "composer-text":
        composer.draft_text = lambda: b""
    composers = {
        "no-composer": [],
        "two-composers": [composer, ConsoleComposerBar()],
        "subclass": [Subclass()],
    }.get(shape, [composer])
    view = ChatScreen(SimpleNamespace(app_config={}))
    view.query = lambda kind: composers
    if shape == "transition":
        view._session._console_draft_switch_snapshot = ("session", "", 1)
    stash = {
        "stash": SimpleNamespace(text="", segments=[]),
        "text": ConsoleDraftStash([], b"", False),
    }.get(shape)
    view._console_pending_send = (
        SimpleNamespace(stash=None)
        if shape == "pending"
        else _ConsolePendingSend("session", stash, object())
    )
    assert probe_unsaved_editors(editors=(view,)) == (
        UnsavedEditor("Editor", "unknown-editor-state"),
    )


def test_unknown_store_does_not_execute_sessions():
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    runtime = ConsoleRuntime(SimpleNamespace())
    runtime.set_chat_store(
        SimpleNamespace(sessions=lambda: pytest.fail("unknown store called"))
    )
    assert (
        probe_unsaved_editors(console_runtime=runtime)[0].reason
        == "unknown-editor-state"
    )


def test_viewless_app_attachment_stash_survives_probe_without_store():
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.Chat.attachment_core import PendingAttachment
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    attachment = PendingAttachment(
        "/synthetic",
        "clipboard",
        "image",
        "attachment",
        data=b"unsaved clipboard bytes",
    )
    stash = {"session": (attachment,)}
    app = SimpleNamespace(_console_pending_attachment_stash=stash)
    runtime = ConsoleRuntime(app)
    result = probe_unsaved_editors(console_runtime=runtime)
    assert result[0].reason == "needs-user-save-discard"
    assert runtime.chat_store is None and runtime.view is None
    assert app._console_pending_attachment_stash is stash
    assert stash["session"][0] is attachment
    assert attachment.data == b"unsaved clipboard bytes"


def test_the_probe_reads_the_stash_chat_screen_writes():
    """One name for the writers and the check: ChatScreen's own writer, and the
    H3 image controller's filter, reach what the probe asks about."""
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.Chat.attachment_core import PendingAttachment
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.UI.Console_Modules.image import ConsoleImageController

    attachment = PendingAttachment(
        "/synthetic", "clipboard", "image", "attachment", data=b"bytes"
    )
    store = SimpleNamespace(
        sessions=lambda: [SimpleNamespace(id="session")],
        pending_attachments=lambda _id: [attachment],
    )
    app = SimpleNamespace()
    registry = SimpleNamespace(completions=lambda: ())
    screen = SimpleNamespace(
        app_instance=app,
        _image=SimpleNamespace(_h3_image_edit_registry=lambda: registry),
    )

    def answers():
        issues = probe_unsaved_editors(console_runtime=ConsoleRuntime(app))
        return [issue.reason for issue in issues]

    assert answers() == []
    ChatScreen._stash_console_pending_attachments(screen, store)
    assert answers() == ["needs-user-save-discard"]
    ConsoleImageController._filter_h3_attachment_from_app_stash(
        screen, "session", attachment.attachment_id
    )
    assert answers() == []


@pytest.mark.parametrize("stash", [None, [], {"session": []}, {"session": (object(),)}])
def test_malformed_app_attachment_stash_refuses(stash):
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime

    app = SimpleNamespace(_console_pending_attachment_stash=stash)
    assert (
        probe_unsaved_editors(console_runtime=ConsoleRuntime(app))[0].reason
        == "unknown-editor-state"
    )
    assert app._console_pending_attachment_stash is stash


def test_retained_settings_draft_is_not_restored_or_discarded():
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.Navigation.screen_state_store import (
        RuntimeIdentity,
        ScreenStateStore,
    )
    from tldw_chatbook.state.settings_config_models import (
        SettingsCategoryId,
        SettingsDraft,
    )

    draft = SettingsDraft(
        SettingsCategoryId.STORAGE, {"media_db_path": "old"}, {"media_db_path": "new"}
    )
    store = ScreenStateStore()
    store.save(
        "settings",
        {
            "active_category": "storage",
            "settings_drafts": {SettingsCategoryId.STORAGE: draft},
        },
        RuntimeIdentity("server", "other"),
    )
    envelope = store._entries["settings"]
    result = probe_unsaved_editors(screen_state_store=store)
    assert result[0].reason == "needs-user-save-discard"
    assert store._entries["settings"] is envelope
    assert envelope.snapshot["settings_drafts"][SettingsCategoryId.STORAGE] is draft
    assert draft.values == {"media_db_path": "new"}


def test_clean_settings_overview_passes_without_constructing_forms():
    from textual.containers import Vertical
    from textual.screen import Screen

    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors

    screen = object.__new__(SettingsScreen)
    Screen.__init__(screen)
    screen._settings_drafts = {}
    screen._category_panel_states = {}
    screen._speech_tts_draft_snapshot = None
    screen._speech_tts_draft_state = None
    screen._speech_tts_original_state = None
    screen._category_pane_swap_pending = False
    screen.set_reactive(SettingsScreen.active_category, "overview")
    screen.query_one = lambda *args: Vertical(id="settings-overview-card")
    assert probe_unsaved_editors(editors=(screen,)) == ()


@pytest.mark.parametrize("changed", [False, True])
def test_settings_storage_reads_live_inputs_before_draft_event(changed):
    from textual.screen import Screen
    from textual.widgets import Input

    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors

    screen = object.__new__(SettingsScreen)
    Screen.__init__(screen)
    screen.app_instance = SimpleNamespace(app_config={"database": {}})
    screen._settings_drafts = {}
    screen._category_panel_states = {}
    screen._speech_tts_draft_snapshot = None
    screen._speech_tts_draft_state = None
    screen._speech_tts_original_state = None
    screen._category_pane_swap_pending = False
    screen.set_reactive(SettingsScreen.active_category, "storage")
    values = SettingsScreen._storage_loaded_values(screen)
    controls = {}
    for key, value in values.items():
        control = Input()
        control.set_reactive(
            Input.value, "unsaved" if changed and key == "media_db_path" else str(value)
        )
        controls[SettingsScreen._storage_field_selector(screen, key)] = control
    screen.query_one = lambda selector, expected: controls[selector]
    result = probe_unsaved_editors(editors=(screen,))
    assert bool(result) is changed
    assert screen._settings_drafts == {}


def _retained_console_snapshot():
    from tldw_chatbook.UI.Screens.chat_screen_state import TaskResumeState

    return {
        "interface_type": "native_console",
        "native_console_state": {
            "version": "1.0",
            "task_resume_state": TaskResumeState().to_dict(),
            "image_view_modes": {},
            "library_rag_source_types": ["media"],
            "pending_console_launch": None,
            "pending_console_launch_revision": 0,
            "console_evidence_sent_notice": None,
            "suspended_conversation_settings": None,
            "suspended_conversation_settings_token": None,
            "pending_conversation_settings_return_target": None,
        },
    }


@pytest.mark.parametrize(
    "pending",
    [
        None,
        "pending_console_launch",
        "pending_approval",
        "pending_skill_install",
        "pending_skill_script",
        "pending_question",
        "pending_chat_create",
        "suspended_conversation_settings",
        "unknown_nested",
    ],
)
def test_retained_console_nested_authoring_is_not_assumed_passive(pending):
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.Navigation.screen_state_store import (
        RuntimeIdentity,
        ScreenStateStore,
    )

    snapshot = _retained_console_snapshot()
    native = snapshot["native_console_state"]
    if pending in {"pending_console_launch", "suspended_conversation_settings"}:
        native[pending] = {"evidence": "not submitted"}
    elif pending is not None:
        native["task_resume_state"][pending] = {"draft": "pending"}
    store = ScreenStateStore()
    store.save("chat", snapshot, RuntimeIdentity("local"))
    envelope = store._entries["chat"]
    result = probe_unsaved_editors(screen_state_store=store)
    assert bool(result) is (pending is not None)
    assert store._entries["chat"] is envelope
    assert envelope.snapshot["native_console_state"] is native


@pytest.mark.parametrize(
    "route,snapshot",
    [
        ("unknown", {}),
        ("settings", {"new_editor_draft": "text"}),
        ("chat", {"native_console_state": {"new_editor_draft": "text"}}),
    ],
)
def test_retained_unknown_route_or_shape_refuses_without_discard(route, snapshot):
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.Navigation.screen_state_store import (
        RuntimeIdentity,
        ScreenStateStore,
    )

    store = ScreenStateStore()
    store.save(route, snapshot, RuntimeIdentity("local"))
    envelope = store._entries[route]
    assert (
        probe_unsaved_editors(screen_state_store=store)[0].reason
        == "unknown-editor-state"
    )
    assert store._entries[route] is envelope


def test_empty_retained_settings_and_home_do_not_construct_owners():
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.Navigation.screen_state_store import (
        RuntimeIdentity,
        ScreenStateStore,
    )

    store = ScreenStateStore()
    store.save(
        "settings",
        {"active_category": "overview", "settings_drafts": {}},
        RuntimeIdentity("local"),
    )
    store.save("home", {}, RuntimeIdentity("local"))
    assert probe_unsaved_editors(screen_state_store=store) == ()


@pytest.mark.parametrize("changed", [False, True])
def test_retained_speech_realtime_draft_is_compared_without_panel_sync(changed):
    from dataclasses import replace

    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.Navigation.screen_state_store import (
        RuntimeIdentity,
        ScreenStateStore,
    )
    from tldw_chatbook.UI.Speech.settings_speech_tts import (
        load_global_speech_tts_state,
    )
    from tldw_chatbook.Widgets.Settings_Widgets.speech_tts_settings_panel import (
        SpeechTTSPanelDraftSnapshot,
        _RealtimeSettingsDraft,
    )

    realtime = _RealtimeSettingsDraft(
        False, "openai", "gpt-realtime", "", "30", "auto", "semantic_vad", "0.5", "500",
        "", False,
    )
    snapshot = SpeechTTSPanelDraftSnapshot(
        state=load_global_speech_tts_state({}),
        original_state=load_global_speech_tts_state({}),
        realtime_draft=replace(realtime, enabled=changed),
        realtime_original=realtime,
        configure_provider="audio_cpp",
        draft_revision=1,
    )
    store = ScreenStateStore()
    store.save(
        "settings", {"speech_tts_panel_draft": snapshot}, RuntimeIdentity("local")
    )
    assert bool(probe_unsaved_editors(screen_state_store=store)) is changed
    assert store._entries["settings"].snapshot["speech_tts_panel_draft"] is snapshot


@pytest.mark.parametrize("changed", [False, True])
def test_retained_speech_pipeline_voice_draft_is_compared(changed):
    """A pipeline voice edit typed just before leaving reaches save_state in
    the panel's draft before DraftModified marks settings_drafts, so the
    Speech snapshot is the only place it shows. The check compared the state
    and Realtime pairs only and called the visit clean (TASK-33007)."""
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.Navigation.screen_state_store import (
        RuntimeIdentity,
        ScreenStateStore,
    )
    from tldw_chatbook.UI.Speech.settings_speech_tts import (
        load_global_speech_tts_state,
    )
    from tldw_chatbook.Widgets.Settings_Widgets.speech_tts_panel_types import (
        _PipelineVoiceSettingsDraft,
    )
    from tldw_chatbook.Widgets.Settings_Widgets.speech_tts_settings_panel import (
        SpeechTTSPanelDraftSnapshot,
        _RealtimeSettingsDraft,
    )

    realtime = _RealtimeSettingsDraft(
        False, "openai", "gpt-realtime", "", "30", "auto", "semantic_vad", "0.5", "500",
        "", False,
    )
    snapshot = SpeechTTSPanelDraftSnapshot(
        state=load_global_speech_tts_state({}),
        original_state=load_global_speech_tts_state({}),
        realtime_draft=realtime,
        realtime_original=realtime,
        configure_provider="audio_cpp",
        draft_revision=1,
        pipeline_voice_draft=_PipelineVoiceSettingsDraft(
            "2000" if changed else "700", True
        ),
        pipeline_voice_original=_PipelineVoiceSettingsDraft("700", True),
    )
    store = ScreenStateStore()
    store.save(
        "settings",
        {"settings_drafts": {}, "speech_tts_panel_draft": snapshot},
        RuntimeIdentity("local"),
    )
    assert bool(probe_unsaved_editors(screen_state_store=store)) is changed


@pytest.mark.parametrize("route", ["library", "personas", "stts"])
@pytest.mark.parametrize("changed", [False, True])
def test_retained_navigation_snapshots_are_clean_without_losing_drafts(route, changed):
    from dataclasses import asdict

    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.Library.library_media_state import MediaBrowseScope
    from tldw_chatbook.Library.library_prompts_state import PromptBrowseScope
    from tldw_chatbook.UI.Navigation.screen_state_store import (
        RuntimeIdentity,
        ScreenStateStore,
    )
    from tldw_chatbook.Widgets.Persona_Widgets.personas_state import (
        PersonasWorkbenchState,
    )

    snapshots = {
        "library": {
            "selected_note_id": "saved-note",
            "library_notes_view": "editor",
            "library_media_scope": asdict(MediaBrowseScope()),
            "library_prompts_scope": asdict(PromptBrowseScope()),
            "library_rag_results": (),
            "library_rag_diagnostics": {},
        },
        "personas": {
            "personas_workbench": asdict(PersonasWorkbenchState()),
            "personas_preview": {
                "greeting": "Hello",
                "history": [{"role": "user", "content": "Test"}],
                "seeded_for": "saved",
                "greeting_index": 0,
            },
        },
        "stts": {"speech_playground_axes": {"tts-provider-select": "audio_cpp"}},
    }
    snapshot = snapshots[route]
    if changed:
        if route == "personas":
            snapshot["personas_workbench"]["has_unsaved_changes"] = True
        else:
            snapshot["unrecognized_draft"] = "unsaved"
    store = ScreenStateStore()
    store.save(route, snapshot, RuntimeIdentity("local"))
    envelope = store._entries[route]
    assert bool(probe_unsaved_editors(screen_state_store=store)) is changed
    assert store._entries[route] is envelope


@pytest.mark.parametrize("loaded_notes", [False, True])
def test_actual_library_navigation_snapshot_is_clean(loaded_notes):
    from copy import deepcopy

    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_NOTES
    from tldw_chatbook.UI.Navigation.screen_state_store import (
        RuntimeIdentity,
        ScreenStateStore,
    )
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen

    screen = LibraryScreen(
        SimpleNamespace(app_config={}, file_notes_session_owner=None)
    )
    screen._library_selected_row_id = LIBRARY_ROW_BROWSE_NOTES
    screen._library_loaded = loaded_notes
    snapshot = screen.save_state()
    before = deepcopy(snapshot)
    store = ScreenStateStore()
    store.save("library", snapshot, RuntimeIdentity("local"))
    assert probe_unsaved_editors(screen_state_store=store) == ()
    assert snapshot == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("unrecognized_draft", "unsaved"),
        ("library_continue_receipt", {"version": 1, "draft": "unsaved"}),
        ("library_skills_scope", {"draft": "unsaved"}),
        ("library_collections_page", True),
        ("conversation_archive_scope", "unknown"),
        ("library_export_last_items", -1),
        ("library_export_last_bytes", "unsaved"),
    ],
)
def test_actual_library_navigation_unknown_state_refuses(field, value):
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.Navigation.screen_state_store import (
        RuntimeIdentity,
        ScreenStateStore,
    )
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen

    snapshot = LibraryScreen(
        SimpleNamespace(app_config={}, file_notes_session_owner=None)
    ).save_state()
    snapshot[field] = value
    store = ScreenStateStore()
    store.save("library", snapshot, RuntimeIdentity("local"))
    assert (
        probe_unsaved_editors(screen_state_store=store)[0].reason
        == "unknown-editor-state"
    )
    assert snapshot[field] is value


@pytest.mark.parametrize("changed", [False, True])
def test_speech_profile_modal_reads_actual_input_baselines(changed):
    from textual.screen import Screen
    from textual.widgets import Input

    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.stts_profile_library import TTSProfileEditorModal

    modal = object.__new__(TTSProfileEditorModal)
    Screen.__init__(modal)
    modal.initial_draft = None
    modal.initial_name, modal.initial_model_id, modal.initial_voice_id = (
        "Saved",
        "model",
        None,
    )
    controls = {}
    for name, value in (
        ("name", "Changed" if changed else "Saved"),
        ("model", "model"),
        ("voice", ""),
    ):
        control = Input()
        control.set_reactive(Input.value, value)
        controls[f"#stts-profile-editor-{name}"] = control
    modal.query_one = lambda selector, cls: controls[selector]
    assert bool(probe_unsaved_editors(editors=(modal,))) is changed


@pytest.mark.parametrize("change", [None, "text", "reference", "clone", "pending"])
def test_speech_screen_routes_to_existing_playground_controls(change):
    import asyncio

    from textual.screen import Screen
    from textual.widget import Widget
    from textual.widgets import TextArea

    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.Speech.speech_playback_mixin import EXAMPLE_TEXTS
    from tldw_chatbook.UI.Speech.speech_playground_pane import SpeechPlaygroundPane
    from tldw_chatbook.UI.STTS_Window import STTSWindow

    pane = object.__new__(SpeechPlaygroundPane)
    Widget.__init__(pane)
    control = TextArea("User draft" if change == "text" else EXAMPLE_TEXTS[0])
    pane.query_one = lambda selector, cls: control
    pane.reference_audio_path = "reference" if change == "reference" else None
    pane.higgs_reference_audio_path = None
    pane._clone_setup_source_path = "clone" if change == "clone" else None
    pane._clone_setup_canonical = None
    pane._active_profile_name_modal = None
    pane._clone_setup_validation_task = object() if change == "pending" else None
    pane._clone_setup_retained_tasks = set()
    window = object.__new__(STTSWindow)
    Widget.__init__(window)
    window._view_mount_lock = asyncio.Lock()
    window._mounted_view = "playground"
    window.set_reactive(STTSWindow.current_view, "playground")
    window._pending_adopted_preset = None
    window.query_one = lambda cls: pane
    screen = object.__new__(STTSScreen)
    Screen.__init__(screen)
    screen.stts_window = window
    assert bool(probe_unsaved_editors(editors=(screen, window))) is (change is not None)
    assert control.text == ("User draft" if change == "text" else EXAMPLE_TEXTS[0])


@pytest.mark.parametrize(
    "case,answer",
    [
        ("busy", (("Editor", "unknown-editor-state"),)),
        ("moving", (("Editor", "unknown-editor-state"),)),
        ("adopted", (("Studio preferences", "needs-user-save-discard"),)),
        ("tool", (("Editor", "unknown-editor-state"),)),
        ("custom", (("Editor", "unknown-editor-state"),)),
        ("profiles", (("Speech profiles", "needs-user-save-discard"),)),
    ],
)
def test_speech_window_answers_then_asks_its_mounted_pane(case, answer, monkeypatch):
    import asyncio

    from textual.widget import Widget

    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.stts_profile_library import STTSProfileLibrary
    from tldw_chatbook.UI.STTS_Window import STTSWindow

    class Custom(STTSProfileLibrary):
        pass

    pane = object.__new__(Custom if case == "custom" else STTSProfileLibrary)
    Widget.__init__(pane)
    monkeypatch.setattr(
        STTSProfileLibrary,
        "profile_maintenance_state",
        lambda self: "needs-user-save/discard",
    )
    window = object.__new__(STTSWindow)
    Widget.__init__(window)
    window._view_mount_lock = asyncio.Lock()
    if case == "busy":
        asyncio.run(window._view_mount_lock.acquire())
    view = "effects" if case == "tool" else "profiles"
    window._mounted_view = "settings" if case == "moving" else view
    window.set_reactive(STTSWindow.current_view, view)
    window._pending_adopted_preset = object() if case == "adopted" else None
    window.query_one = lambda cls: pane
    issues = probe_unsaved_editors(editors=(window,))
    assert tuple((i.label, i.reason) for i in issues) == answer


@pytest.mark.parametrize("dirty", [False, True])
def test_speech_window_asks_the_voice_mixer(dirty):
    """The Voice Mixer answers for its draft instead of reading as unknown."""
    import asyncio

    from textual.widget import Widget

    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.TTS.kokoro_voice_mix import MixTerm
    from tldw_chatbook.UI.Speech.voice_mixer_model import MixerDraft
    from tldw_chatbook.UI.Speech.voice_mixer_pane import VoiceMixerPane
    from tldw_chatbook.UI.STTS_Window import STTSWindow

    pane = VoiceMixerPane()
    if dirty:
        pane.draft = MixerDraft(terms=(MixTerm("af_sky", 1.0),))
    window = object.__new__(STTSWindow)
    Widget.__init__(window)
    window._view_mount_lock = asyncio.Lock()
    window._mounted_view = "blends"
    window.set_reactive(STTSWindow.current_view, "blends")
    window._pending_adopted_preset = None
    window.query_one = lambda cls: pane if cls is VoiceMixerPane else None
    issues = probe_unsaved_editors(editors=(window,))
    expected = [("Voice Mixer", "needs-user-save-discard")] if dirty else []
    assert [(i.label, i.reason) for i in issues] == expected


@pytest.mark.parametrize("changed", [False, True])
def test_speech_preferences_reads_visible_controls_without_staging(changed):
    from textual.widget import Widget
    from textual.widgets import Input, Select, Switch

    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.TTS.preferences import TTSPreferencesSnapshot
    from tldw_chatbook.TTS.studio_preferences import StudioTTSPreferencesSnapshot
    from tldw_chatbook.UI.Speech.speech_settings_pane import SpeechSettingsPane

    pane = object.__new__(SpeechSettingsPane)
    Widget.__init__(pane)
    pane._is_mounted = True
    pane._dirty = False
    pane._saved_snapshot = StudioTTSPreferencesSnapshot()
    pane._global_preferences = TTSPreferencesSnapshot(
        "audio_cpp", "first_available", None, "server_default", None, "wav", 1.0
    )
    controls = {}
    for name in ("provider", "model-mode", "voice-mode"):
        select = Select([("Inherit", "__inherit__")])
        select.set_reactive(Select.value, "__inherit__")
        controls[f"#studio-tts-{name}"] = select
    for name in ("model-id", "voice-id"):
        controls[f"#studio-tts-{name}"] = Input()
    toggle = Switch()
    toggle.set_reactive(
        Switch.value,
        not pane._saved_snapshot.auto_play
        if changed
        else pane._saved_snapshot.auto_play,
    )
    controls["#studio-tts-auto-play"] = toggle
    pane.query_one = lambda selector, cls: controls[selector]
    assert bool(probe_unsaved_editors(editors=(pane,))) is changed
    assert pane._dirty is False


@pytest.mark.parametrize("state", ["ready", "draft", "pending"])
def test_speech_profile_library_uses_existing_maintenance_state(state):
    from textual.widget import Widget

    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.stts_profile_library import STTSProfileLibrary

    pane = object.__new__(STTSProfileLibrary)
    Widget.__init__(pane)
    draft = object() if state == "draft" else None
    pane._retained_editor_draft = draft
    pane._active_modal = None
    pane._active_bundle_handle = None
    pane._bundle_cleanup_failed = False
    pane._action_calls = {object()} if state == "pending" else set()
    pane._export_workers = set()
    pane._bundle_invalidation_tasks = set()
    pane._active_page_task = None
    pane._retained_cleanup_task = None
    pane._export_operations = set()
    pane._live = True
    pane._export_unqualified = False
    result = probe_unsaved_editors(editors=(pane,))
    assert bool(result) is (state != "ready")
    assert pane._retained_editor_draft is draft


@pytest.mark.parametrize(
    "route,snapshot",
    [
        ("library", {"library_media_scope": {"query": "draft", "unexpected": True}}),
        (
            "personas",
            {
                "personas_preview": {
                    "greeting": "test",
                    "history": [{"role": "user", "content": "test", "draft": "hidden"}],
                    "seeded_for": None,
                    "greeting_index": 0,
                }
            },
        ),
        (
            "stts",
            {
                "speech_playground_axes": {
                    "tts-provider-select": "audio_cpp",
                    "hidden_draft": "text",
                }
            },
        ),
    ],
)
def test_retained_navigation_unknown_nested_shape_refuses(route, snapshot):
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.Navigation.screen_state_store import (
        RuntimeIdentity,
        ScreenStateStore,
    )

    store = ScreenStateStore()
    store.save(route, snapshot, RuntimeIdentity("local"))
    assert (
        probe_unsaved_editors(screen_state_store=store)[0].reason
        == "unknown-editor-state"
    )


@pytest.mark.parametrize("mode,blocked", [("list", False), ("empty", True), ("unknown", True)])
def test_closed_installed_notes_work_pane_has_no_draft(mode, blocked):
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors

    pane = LibraryNoteWorkPane(mode=mode)
    assert bool(probe_unsaved_editors(editors=(pane,))) is blocked
    assert pane.mode == mode


@pytest.mark.parametrize("state", ["dirty", "saving", "in_conflict"])
def test_closed_notes_work_pane_preserves_screen_session_refusal(state):
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen

    screen = LibraryScreen(SimpleNamespace(app_config={}, file_notes_session_owner=None))
    snapshot = SimpleNamespace(dirty=False, saving=False, in_conflict=False)
    setattr(snapshot, state, True)
    screen._library_note_session = SimpleNamespace(snapshot=snapshot)
    pane = LibraryNoteWorkPane(mode="list")
    issues = probe_unsaved_editors(editors=(screen, pane))
    assert any(issue.reason == "needs-user-save-discard" for issue in issues)
    assert getattr(snapshot, state) is True


def test_custom_notes_work_pane_remains_unknown():
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors

    class CustomPane(LibraryNoteWorkPane):
        pass

    assert probe_unsaved_editors(editors=(CustomPane(mode="list"),))[0].reason == "unknown-editor-state"


@pytest.mark.parametrize("busy", [False, True])
def test_installed_library_prompt_mutation_state_is_checked(busy):
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen

    screen = LibraryScreen(SimpleNamespace(app_config={}, file_notes_session_owner=None))
    screen._prompts_state.mutation_in_flight = busy
    assert bool(probe_unsaved_editors(editors=(screen,))) is busy
    assert screen._prompts_state.mutation_in_flight is busy


def _resolve_state_key(node, namespace):
    import ast

    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return namespace[node.id]
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return getattr(namespace[node.value.id], node.attr)
    raise AssertionError(f"unreadable state key: {ast.unparse(node)}")


def _written_state_keys(function, namespace, name="state", returns=True) -> set:
    """The keys ``function`` writes into its dict ``name``, read from source.

    Fails closed: ``name`` may only be bound to a fresh ``{}``, subscripted,
    handed whole to a helper (followed under that helper's own parameter
    name, positional or keyword) or, in save_state itself, returned bare.
    Any other use (a dict literal, ``|=``, ``{**name}``, ``name.update``)
    could write a key this walker cannot read, so it raises instead.
    """
    import ast
    import inspect
    import sys
    import textwrap

    def follow(helper, parameter):
        module = vars(sys.modules[helper.__module__])
        return _written_state_keys(helper, module, parameter, returns=False)

    keys = set()
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    parents = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    for node in ast.walk(tree):
        if returns and isinstance(node, ast.Return):
            assert isinstance(node.value, ast.Name) and node.value.id == name, (
                f"save_state must return the bare {name}: {ast.unparse(node)}"
            )
        if not (isinstance(node, ast.Name) and node.id == name):
            continue
        parent = parents[node]
        if isinstance(node.ctx, ast.Store):
            assert (
                isinstance(parent, (ast.Assign, ast.AnnAssign))
                and isinstance(parent.value, ast.Dict)
                and not parent.value.keys
            ), f"{name} is bound to more than a fresh {{}}: {ast.unparse(parent)}"
        elif isinstance(parent, ast.Subscript) and parent.value is node:
            if isinstance(parent.ctx, ast.Store):
                keys.add(_resolve_state_key(parent.slice, namespace))
        elif isinstance(parent, ast.Call) and node in parent.args:
            assert not any(isinstance(arg, ast.Starred) for arg in parent.args)
            helper = _resolve_state_key(parent.func, namespace)
            parameters = list(inspect.signature(helper).parameters)
            keys |= follow(helper, parameters[parent.args.index(node)])
        elif isinstance(parent, ast.keyword) and parent.arg is not None:
            keys |= follow(_resolve_state_key(parents[parent].func, namespace), parent.arg)
        elif not (returns and isinstance(parent, ast.Return)):
            raise AssertionError(
                f"{name} is used in a way this pin cannot read: {ast.unparse(parent)}"
            )
    return keys


# Toy save_state shapes the key pin below must not be slipped past (an
# independent review of #3057 ran each against the walker and got set()).
def _toy_keep(screen, snapshot):
    snapshot["k"] = 1


def _toy_keep_state(screen, state):
    state["k"] = 1


def _toy_dict_literal(self):
    state: dict = {"k": 1}
    return state


def _toy_or_equals(self):
    state: dict = {}
    state |= {"k": 1}
    return state


def _toy_rebound_spread(self):
    state: dict = {}
    state = {**state, "k": 1}
    return state


def _toy_keyword(self):
    state: dict = {}
    _toy_keep_state(self, state=state)
    return state


def _toy_renamed_parameter(self):
    state: dict = {}
    _toy_keep(self, state)
    return state


def _toy_return_spread(self):
    state: dict = {}
    return {**state, "k": 1}


def _toy_return_or(self):
    state: dict = {}
    return state | {"k": 1}


@pytest.mark.parametrize(
    "toy",
    [
        _toy_dict_literal,
        _toy_or_equals,
        _toy_rebound_spread,
        _toy_keyword,
        _toy_renamed_parameter,
        _toy_return_spread,
        _toy_return_or,
    ],
    ids=lambda toy: toy.__name__.removeprefix("_toy_"),
)
def test_save_state_key_pin_reads_or_refuses_every_way_a_key_is_written(toy):
    """Each toy writes the key "k". The pin's walker must report it (a
    keyword or a renamed helper parameter) or refuse the shape (a dict
    literal, |=, a rebinding, a return that is not the bare dict), never
    return set() as it did for all of them (TASK-33007)."""
    try:
        keys = _written_state_keys(toy, globals())
    except AssertionError:
        return
    assert keys == {"k"}, f"{toy.__name__} slipped a key past the pin"


def test_retained_settings_check_knows_every_key_settings_save_state_writes():
    """The retained check refuses a Settings key it does not know, so a key
    save_state gains turns every kept visit into "unknown-editor-state" and
    recovery mode refuses (hooks_snapshot, unsaved_titles and
    snapshot_preferences did, TASK-33007). Read from the source, so a key
    written only on one branch, or by a helper handed ``state``, counts."""
    import sys

    from tldw_chatbook.Backup_Recovery.unsaved_editors import SETTINGS_SNAPSHOT_KEYS
    from tldw_chatbook.UI.Settings_Modules import settings_quit_guard

    namespace = {
        **vars(sys.modules[SettingsScreen.__module__]),
        "quit_guard": settings_quit_guard,  # save_state's local import
    }
    assert _written_state_keys(SettingsScreen.save_state, namespace) == (
        SETTINGS_SNAPSHOT_KEYS
    )


def _exact_type_name_pairs() -> set[tuple[str, str]]:
    """Every (module, name) pair ``unsaved_editors._exact`` is asked about.

    Collects literal ``_exact(x, "<module>", "<Name>")`` calls, calls whose
    module is a function-local ``module = "<...>"`` literal, and literal
    ``("<module>", "<Name>"[, label])`` tuples that feed ``module, name``.
    An unresolvable call site fails the test with its line number.
    """
    import ast
    import re
    from pathlib import Path

    import tldw_chatbook.Backup_Recovery.unsaved_editors as target

    dotted = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*(\.[A-Za-z_][A-Za-z_0-9]*)+$")

    def literal(node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return None

    tree = ast.parse(Path(target.__file__).read_text(encoding="utf-8"))
    pairs: set[tuple[str, str]] = set()
    unresolved: list[int] = []
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        assigns = [
            (node.lineno, node.targets[0].id, literal(node.value))
            for node in ast.walk(func)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and literal(node.value) is not None
        ]

        def bound_before(var: str, line: int) -> str | None:
            """The nearest preceding literal assignment to ``var`` in this function."""
            earlier = [(n, v) for n, t, v in assigns if t == var and n < line]
            return max(earlier)[1] if earlier else None

        tuple_pairs = set()
        for node in ast.walk(func):
            if isinstance(node, ast.Tuple) and len(node.elts) in (2, 3):
                mod, name = literal(node.elts[0]), literal(node.elts[1])
                if mod and name and dotted.match(mod) and name.isidentifier():
                    tuple_pairs.add((mod, name))
        pairs |= tuple_pairs
        for node in ast.walk(func):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "_exact"
                and len(node.args) == 3
            ):
                continue
            mod_arg, name_arg = node.args[1], node.args[2]
            if literal(mod_arg) and literal(name_arg):
                pairs.add((literal(mod_arg), literal(name_arg)))
            elif (
                isinstance(mod_arg, ast.Name)
                and bound_before(mod_arg.id, node.lineno)
                and literal(name_arg)
            ):
                pairs.add((bound_before(mod_arg.id, node.lineno), literal(name_arg)))
            elif (
                isinstance(mod_arg, ast.Name)
                and isinstance(name_arg, ast.Name)
                and tuple_pairs
            ):
                continue  # fed by the literal tuples collected above
            else:
                unresolved.append(node.lineno)
    assert not unresolved, f"unresolvable _exact call sites at lines {unresolved}"
    return pairs


def test_exact_type_names_point_at_their_defining_modules():
    import importlib

    pairs = _exact_type_name_pairs()
    # 35 -> 33 (TASK-36948.3): ChatScreen checks its own pending-send and
    # draft-stash types, so the probe no longer names them. 33 -> 30
    # (TASK-41049): ScreenStateStore checks its own entries and ConsoleRuntime
    # its own stash.
    assert len(pairs) >= 30, f"collector found only {len(pairs)} pairs"
    wrong = []
    for module, name in sorted(pairs):
        full = "tldw_chatbook." + module
        cls = getattr(importlib.import_module(full), name, None)
        if getattr(cls, "__module__", None) != full:
            wrong.append((module, name, getattr(cls, "__module__", None)))
    assert not wrong, f"_exact() names a module that does not define the class: {wrong}"


@pytest.mark.parametrize(
    "change", ["entries", "envelope", "route", "identity", "snapshot", "key"]
)
def test_kept_snapshots_of_an_unknown_shape_refuse(change):
    """One malformed entry refuses the whole store, whatever the others hold."""
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.Navigation.screen_state_store import (
        RuntimeIdentity,
        ScreenStateStore,
    )

    store = ScreenStateStore()
    store.save("home", {}, RuntimeIdentity("local"))
    assert probe_unsaved_editors(screen_state_store=store) == ()
    envelope = store._entries["home"]
    if change == "entries":
        store._entries = list(store._entries.items())
    elif change == "envelope":
        store._entries["home"] = SimpleNamespace(**{
            name: getattr(envelope, name)
            for name in ("canonical_route", "runtime_identity", "snapshot")
        })
    elif change == "route":
        envelope.canonical_route = "chat"
    elif change == "identity":
        envelope.runtime_identity = object()
    elif change == "snapshot":
        envelope.snapshot = []
    else:
        store._entries[1] = store._entries.pop("home")
    issues = probe_unsaved_editors(screen_state_store=store)
    assert [(i.label, i.reason) for i in issues] == [
        ("Retained screens", "unknown-editor-state")
    ]


def test_kept_snapshots_are_read_on_the_owner_thread_only():
    import threading

    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.Navigation.screen_state_store import (
        RuntimeIdentity,
        ScreenStateStore,
    )

    store = ScreenStateStore()
    store.save("home", {}, RuntimeIdentity("local"))
    answers = []
    thread = threading.Thread(
        target=lambda: answers.extend(probe_unsaved_editors(screen_state_store=store))
    )
    thread.start()
    thread.join()
    assert [issue.reason for issue in answers] == ["unknown-editor-state"]


#: The owners that answer through ``has_unsaved_editor_state``.
OWNERS = [
    ("UI.Screens.chat_screen", "ChatScreen"),
    ("UI.Screens.settings_screen", "SettingsScreen"),
    ("UI.Screens.library_screen", "LibraryScreen"),
    ("Widgets.Library.library_file_notes_workspace", "LibraryFileNotesWorkspace"),
    ("UI.Screens.personas_screen", "PersonasScreen"),
    ("UI.STTS_Window", "STTSWindow"),
    ("UI.Speech.speech_playground_pane", "SpeechPlaygroundPane"),
    ("UI.Speech.voice_mixer_pane", "VoiceMixerPane"),
]


@pytest.mark.parametrize("module,name", OWNERS)
@pytest.mark.parametrize(
    "answer",
    [RuntimeError("busy"), ValueError("shape"), OSError("gone"), "missing", "yes", 0],
    ids=["RuntimeError", "ValueError", "OSError", "missing", "text", "number"],
)
def test_an_owner_that_cannot_answer_is_unknown_never_clean(
    module, name, answer, monkeypatch
):
    """Whatever an owner raises, a method it lost, and an answer that is no
    bool are all unknown: none may read as clean or stop the check."""
    import importlib

    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors

    cls = getattr(importlib.import_module("tldw_chatbook." + module), name)

    def respond(self):
        if isinstance(answer, Exception):
            raise answer
        return answer

    if answer == "missing":
        monkeypatch.delattr(cls, "has_unsaved_editor_state")
    else:
        monkeypatch.setattr(cls, "has_unsaved_editor_state", respond)
    issues = probe_unsaved_editors(editors=(object.__new__(cls),))
    assert [issue.reason for issue in issues] == ["unknown-editor-state"]


@pytest.mark.parametrize("error", [RuntimeError, ValueError, OSError, "missing"])
def test_a_kept_state_owner_that_cannot_answer_is_unknown(error, monkeypatch):
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.UI.Navigation.screen_state_store import ScreenStateStore

    def respond(self):
        raise error("no answer")

    for cls, method in (
        (ScreenStateStore, "snapshots"),
        (ConsoleRuntime, "has_unsaved_attachment_stash"),
    ):
        if error == "missing":
            monkeypatch.delattr(cls, method)
        else:
            monkeypatch.setattr(cls, method, respond)
    issues = probe_unsaved_editors(
        console_runtime=ConsoleRuntime(SimpleNamespace()),
        screen_state_store=ScreenStateStore(),
    )
    assert {(issue.label, issue.reason) for issue in issues} == {
        ("Retained screens", "unknown-editor-state"),
        ("Console", "unknown-editor-state"),
    }


# --- Settings as mounted (TASK-41049); more in
# Tests/UI/test_settings_state_line_unsaved_count.py and, for every untouched
# category, Tests/UI/test_settings_category_sweep.py.


def _settings_host():
    from Tests.UI.test_destination_shells import DestinationHarness, _build_test_app

    return DestinationHarness(_build_test_app(), "settings")


async def _settle(pilot):
    """Let the workers and their refreshes end; a load that was superseded
    (cancelled) has ended too."""
    from textual.worker import WorkerCancelled

    try:
        await pilot.app.workers.wait_for_complete()
    except WorkerCancelled:
        pass
    await pilot.pause()


async def _open_settings(host, pilot):
    from Tests.UI.test_destination_shells import _active_destination_screen

    await _settle(pilot)
    return _active_destination_screen(host)


async def _open_category(pilot, category, settle=True):
    from Tests.UI.test_settings_category_sweep import _wait_for

    screen = pilot.app.screen
    screen._select_category(category)
    assert await _wait_for(
        pilot,
        lambda: (
            screen.active_category == category
            and not screen._category_pane_swap_pending
        ),
    ), category
    if settle:
        await _settle(pilot)


async def _reads(pilot, screen, expected):
    """Whether the check comes to ``expected`` once a save's report lands."""
    from Tests.UI.test_settings_category_sweep import _wait_for

    return await _wait_for(pilot, lambda: _checked(screen) == expected)


def _checked(screen):
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors

    return tuple((i.label, i.reason) for i in probe_unsaved_editors(editors=(screen,)))


_UNKNOWN = (("Editor", "unknown-editor-state"),)
_UNSAVED = (("Settings", "needs-user-save-discard"),)


@pytest.mark.asyncio
@private_profile_test
async def test_hidden_raw_toml_and_snapshot_preferences_count(request):
    """Neither is a SettingsDraft; the check used to call Overview clean over
    both, though a restart would lose them."""
    host = _settings_host()
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_settings(host, pilot)
        await _open_category(pilot, "advanced-config")
        editor = screen.query_one("#settings-advanced-config-editor", TextArea)
        editor.insert("# edited\n")
        assert _checked(screen) == _UNSAVED
        await pilot.pause()
        await _open_category(pilot, "overview")
        assert _checked(screen) == _UNSAVED
        raw = screen._advanced_config_settings.state
        raw.text = raw.baseline_text
        assert _checked(screen) == ()

        await _open_category(pilot, "providers-models")
        keep = screen.query_one("#settings-snapshot-keep", Input)
        keep.value = "23"
        assert _checked(screen) == _UNSAVED
        await pilot.pause()
        await _open_category(pilot, "overview")
        assert _checked(screen) == _UNSAVED


@pytest.mark.asyncio
@private_profile_test
async def test_a_dialog_with_fields_over_settings_is_unknown(request):
    """Its text is its own (a prompt, a rule, a name); one without fields, and
    the Backup & Restore screen itself, change no answer."""

    class NameDialog(ModalScreen[None]):
        def compose(self):
            yield Input()

    class Question(ModalScreen[None]):
        def compose(self):
            yield Static("Sure?")

    host = _settings_host()
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_settings(host, pilot)
        for above, answer in (
            (NameDialog(), _UNKNOWN),
            (Question(), ()),
            (Screen(), ()),
        ):
            await host.push_screen(above)
            assert _checked(screen) == answer, above
            await host.pop_screen()
        # Every dialog over Settings counts, not only the first.
        await host.push_screen(Question())
        await host.push_screen(NameDialog())
        assert _checked(screen) == _UNKNOWN
        await host.pop_screen()
        await host.pop_screen()
        # Past a screen of its own, a dialog is that screen's.
        await host.push_screen(Screen())
        await host.push_screen(NameDialog())
        assert _checked(screen) == ()


@pytest.mark.asyncio
@private_profile_test
async def test_a_pick_on_a_list_is_unknown_until_it_is_delivered(request):
    """A Select's list and an OptionList that chooses hold the pick on a queue
    no control's own value or ancestors show."""
    from textual.widgets import OptionList, Select
    from textual.widgets._select import SelectOverlay

    host = _settings_host()
    async with host.run_test(size=(180, 50)) as pilot:
        screen = await _open_settings(host, pilot)
        await _open_category(pilot, "appearance")
        density = screen.query_one("#settings-appearance-density", Select)
        shown = density.value
        assert _checked(screen) == ()
        overlay = density.query_one(SelectOverlay)
        pick = next(
            i for i, (_, v) in enumerate(density._options) if v not in (shown, Select.NULL)
        )
        overlay.post_message(overlay.UpdateSelection(pick))
        assert density.value == shown
        assert _checked(screen) == _UNKNOWN
        assert await _reads(pilot, screen, _UNSAVED)
        density.value = shown
        assert await _reads(pilot, screen, ())

        await _open_category(pilot, "providers-models")
        for name in ("settings-provider-picker", "model-search-picker-results"):
            listed = screen.query_one(f"#{name}", OptionList)
            listed.post_message(events.Key("x", "x"))
            assert _checked(screen) == _UNKNOWN, name
            assert await _reads(pilot, screen, ())


@pytest.mark.asyncio
@private_profile_test
async def test_a_settings_form_nothing_stages_counts_until_it_is_saved(request):
    """Dreams' model and region save on Enter; the quit summary's duration
    when its field is submitted or left."""
    host = _settings_host()
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_settings(host, pilot)
        await _open_category(pilot, "dreams")
        model = screen.query_one("#settings-dreams-model", Input)
        model.value = "typed-model"
        await pilot.pause()
        assert _checked(screen) == _UNSAVED
        await model.action_submit()
        assert await _reads(pilot, screen, ())
        region = screen.query_one("#settings-dreams-region", Input)
        region.value = "North coast"
        await pilot.pause()
        assert _checked(screen) == _UNSAVED
        region.value = ""
        await pilot.pause()
        assert _checked(screen) == ()

        await _open_category(pilot, "providers-models")
        duration = screen.query_one("#settings-session-summary-duration", Input)
        saved, duration.value = duration.value, "9"
        await pilot.pause()
        assert _checked(screen) == _UNSAVED
        await duration.action_submit()
        assert await _reads(pilot, screen, ())
        assert duration.value == "9" != saved


@pytest.mark.asyncio
@private_profile_test
async def test_a_saved_dreams_region_shows_what_was_stored(request):
    """The check folds spaces, composes letters and drops invisible characters;
    the typed text is not what was saved."""
    host = _settings_host()
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_settings(host, pilot)
        await _open_category(pilot, "dreams")
        region = screen.query_one("#settings-dreams-region", Input)
        for typed, stored in (
            ("S\u00e3o  Paulo", "S\u00e3o Paulo"),
            ("Cafe\u0301", "Caf\u00e9"),
            ("North\u200bcoast", "Northcoast"),
            ("Lon\u00addon", "London"),
        ):
            region.value = typed
            await pilot.pause()
            await region.action_submit()
            await pilot.pause()
            await _settle(pilot)
            assert screen._settings_dreams_result == "Region saved.", typed
            assert region.value == stored, typed
            assert await _reads(pilot, screen, ()), typed
        # Enter on a stored region typed another way changes nothing on disk.
        region.value = "Lon\u00addon"
        await pilot.pause()
        await region.action_submit()
        await pilot.pause()
        await _settle(pilot)
        assert region.value == "London"
        assert await _reads(pilot, screen, ())


def _held_dreams_writes(monkeypatch):
    """Hold each Dreams config write until its key is released; they land."""
    import threading
    from collections import defaultdict

    from tldw_chatbook.UI.Screens import settings_screen

    write = settings_screen.apply_settings_mutation_to_cli_config
    release = defaultdict(threading.Event)

    def held(sections, **kwargs):
        [key] = sections["dreams"] or kwargs["delete_keys"]["dreams"]
        assert release[key].wait(30)
        return write(sections, **kwargs)

    monkeypatch.setattr(
        settings_screen, "apply_settings_mutation_to_cli_config", held
    )
    return release


@pytest.mark.asyncio
@private_profile_test
async def test_newer_dreams_text_survives_the_save_before_it(request, monkeypatch):
    """The stored text replaces what was submitted, never what was typed since."""
    release = _held_dreams_writes(monkeypatch)
    host = _settings_host()
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_settings(host, pilot)
        await _open_category(pilot, "dreams")
        for key, submitted, newer in (
            ("region", "Lon\u00addon", "Lon\u00addon East"),
            ("model", "first-model", "first-model-2"),
        ):
            field = screen.query_one(f"#settings-dreams-{key}", Input)
            field.value = submitted
            await pilot.pause()
            await field.action_submit()
            await pilot.pause()
            field.value = newer
            await pilot.pause()
            release[key].set()
            await _settle(pilot)
            assert screen._settings_dreams_result == f"{key.capitalize()} saved."
            assert field.value == newer
            assert await _reads(pilot, screen, _UNSAVED), key
            field.value = {"region": "London"}.get(key, submitted)
            assert await _reads(pilot, screen, ()), key  # what was stored


@pytest.mark.asyncio
@private_profile_test
async def test_dreams_saves_do_not_cancel_each_other(request, monkeypatch):
    """A field saved while the provider's write runs leaves both saved."""
    from textual.widgets import Select

    release = _held_dreams_writes(monkeypatch)
    host = _settings_host()
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_settings(host, pilot)
        await _open_category(pilot, "dreams")
        provider = screen.query_one("#settings-dreams-provider", Select)
        provider.value = next(v for _, v in provider._options if v != provider.value)
        await pilot.pause()
        for key, text in (("model", "m-one"), ("region", "London")):
            field = screen.query_one(f"#settings-dreams-{key}", Input)
            field.value = text
            await pilot.pause()
            await field.action_submit()
            await pilot.pause()
        assert _checked(screen) == _UNKNOWN  # all three are still being written
        for key in ("region", "model", "provider"):
            release[key].set()
        await _settle(pilot)
        assert await _reads(pilot, screen, ())
        assert screen._dreams_provider_select_value(
            screen._dreams_provider_options()
        ) == provider.value


@pytest.mark.asyncio
@private_profile_test
async def test_console_capture_choices_count_until_applied(request):
    """Exchange capture waits for its own Apply; no draft holds a choice."""
    from textual.widgets import Button

    host = _settings_host()
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_settings(host, pilot)
        await _open_category(pilot, "console-behavior")
        box = screen.query_one("#settings-console-trace-pii-redaction", Checkbox)
        box.value = not box.value
        await pilot.pause()
        assert await _reads(pilot, screen, _UNSAVED)
        box.value = not box.value
        await pilot.pause()
        assert await _reads(pilot, screen, ())
        box.value = not box.value
        await pilot.pause()
        screen.query_one("#settings-console-exchange-capture-apply", Button).press()
        await pilot.pause()
        await _settle(pilot)
        assert screen._console_capture_policy.pii_redaction_enabled is box.value
        assert await _reads(pilot, screen, ())


@pytest.mark.asyncio
@private_profile_test
async def test_ticked_models_count_until_added_shown_or_not(request, monkeypatch):
    """A tick stays on the screen until Add to model list saves it, so it
    counts in any category; one whose model is in the list has nothing to save."""
    from textual.widgets import SelectionList

    from tldw_chatbook.config import SHIPPED_SAMPLE_MODEL_IDS
    from tldw_chatbook.LLM_Provider_Catalog import model_discovery_persistence

    async def persist(**kwargs):
        return SimpleNamespace(
            status="saved", message="", saved_model_ids=tuple(kwargs["model_ids"])
        )

    host = _settings_host()
    async with host.run_test(size=(180, 50)) as pilot:
        screen = await _open_settings(host, pilot)
        app = screen.app_instance
        await _open_category(pilot, "providers-models")
        screen._model_discovery_models = tuple(
            SimpleNamespace(model_id=name) for name in ("m-one", "m-two")
        )
        screen._refresh_model_discovery_widgets()
        await pilot.pause()
        assert await _reads(pilot, screen, ())
        screen.query_one("#settings-discovered-models-list", SelectionList).select(
            "m-one"
        )
        await pilot.pause()
        assert screen._model_discovery_selected_model_ids == {"m-one"}
        assert await _reads(pilot, screen, _UNSAVED)
        await _open_category(pilot, "about")
        assert await _reads(pilot, screen, _UNSAVED)
        await _open_category(pilot, "providers-models")
        assert await _reads(pilot, screen, _UNSAVED)

        monkeypatch.setattr(
            model_discovery_persistence,
            "refresh_providers_models",
            lambda app, **_: app.providers_models.update(OpenAI=["m-one"]),
        )
        monkeypatch.setattr(
            app,
            "llm_provider_catalog_scope_service",
            SimpleNamespace(persist_discovered_models_to_settings=persist),
        )
        await screen._save_selected_discovered_provider_models()
        await _settle(pilot)
        assert screen._model_discovery_status.startswith("Added m-one")
        assert screen._model_discovery_selected_model_ids == {"m-one"}  # still ticked
        assert await _reads(pilot, screen, ())
        await _open_category(pilot, "about")
        assert await _reads(pilot, screen, ())

        # Add keeps a shipped sample id out of the list, so its tick is no work.
        sample = sorted(SHIPPED_SAMPLE_MODEL_IDS)[0]
        screen._model_discovery_models = (SimpleNamespace(model_id=sample),)
        screen._model_discovery_selected_model_ids = {sample}
        assert _checked(screen) == ()
        screen._model_discovery_selected_model_ids = {sample, "m-two"}
        assert _checked(screen) == _UNSAVED


@pytest.mark.asyncio
@private_profile_test
async def test_mcp_advanced_payload_counts_only_once_edited(request):
    """Picking a section or an action puts that action's template in the
    payload; only text typed over a template is the user's."""
    from textual.widgets import Select

    from tldw_chatbook.UI.MCP_Modules.mcp_inspector import MCPInspector

    class Service:
        section = "overview"

        async def load_section(self, section):
            self.section = section
            return {}

        def available_actions(self):
            if self.section == "overview":
                return []
            return [
                {"name": name, "label": name, "payload_template": '{"a": "%s"}' % name}
                for name in ("first", "second")
            ]

    host = _settings_host()
    async with host.run_test(size=(211, 51)) as pilot:
        screen = await _open_settings(host, pilot)
        await _open_category(pilot, "tools")
        inspector = screen.query_one(MCPInspector)
        await inspector._reveal_advanced()
        inspector.set_service_context(
            Service(), [("Overview", "overview"), ("Inventory", "inventory")]
        )
        await _settle(pilot)
        assert await _reads(pilot, screen, ())
        payload = screen.query_one("#mcp-adv-payload", TextArea)
        for control, value, shown in (
            ("section", "inventory", "first"),
            ("action", "second", "second"),
        ):
            screen.query_one(f"#mcp-adv-{control}-select", Select).value = value
            await pilot.pause()
            await _settle(pilot)
            assert payload.text == '{"a": "%s"}' % shown
            assert await _reads(pilot, screen, ()), control
        payload.text = '{"a": "mine"}'
        assert _checked(screen) == _UNSAVED
        await pilot.pause()
        assert await _reads(pilot, screen, _UNSAVED)
        screen.query_one("#mcp-adv-section-select", Select).value = "overview"
        await pilot.pause()
        await _settle(pilot)
        assert payload.text == "{}"
        assert await _reads(pilot, screen, ())


@pytest.mark.asyncio
@private_profile_test
async def test_a_dreams_provider_whose_save_failed_is_unsaved(request, monkeypatch):
    """The write failed and the Select still shows the pick."""
    from textual.widgets import Select

    from tldw_chatbook.config import ConfigMutationResult
    from tldw_chatbook.UI.Screens import settings_screen

    applied = False
    monkeypatch.setattr(
        settings_screen,
        "apply_settings_mutation_to_cli_config",
        lambda *_, **__: ConfigMutationResult(applied, applied, "before_replace"),
    )
    host = _settings_host()
    async with host.run_test(size=(120, 35)) as pilot:
        screen = await _open_settings(host, pilot)
        await _open_category(pilot, "dreams")
        provider = screen.query_one("#settings-dreams-provider", Select)
        opened = provider.value
        first, second = [v for _, v in provider._options if v != opened][:2]
        provider.value = first
        await pilot.pause()
        await _settle(pilot)
        assert "Provider was not changed" in screen._settings_dreams_result
        assert await _reads(pilot, screen, _UNSAVED)
        provider.value = opened
        await pilot.pause()
        await _settle(pilot)
        assert await _reads(pilot, screen, ())
        applied = True
        provider.value = second
        await pilot.pause()
        await _settle(pilot)
        assert screen._settings_dreams_result == f"Provider saved: {second}."
        assert await _reads(pilot, screen, ())


@pytest.mark.asyncio
@private_profile_test
async def test_an_mcp_flag_whose_save_failed_shows_what_is_saved(request, monkeypatch):
    """Nothing unsaved stays on screen, so "clean" is true again."""
    from tldw_chatbook.UI.MCP_Modules import mcp_workbench

    host = _settings_host()
    async with host.run_test(size=(211, 51)) as pilot:
        screen = await _open_settings(host, pilot)
        await _open_category(pilot, "tools")
        workbench = screen.query_one(mcp_workbench.MCPWorkbench)
        builtin = next(s for s in workbench._snapshots if s.source == "builtin")
        await workbench._select_server_key(builtin.server_key)
        await _settle(pilot)

        def refuse(*_):
            return False

        def fail(*_):
            raise OSError("read-only")

        for write in (refuse, fail):
            monkeypatch.setattr(mcp_workbench, "save_setting_to_cli_config", write)
            box = screen.query_one("#mcp-builtin-expose-tools", Checkbox)
            saved = box.value
            box.value = not saved
            await pilot.pause()
            await _settle(pilot)
            box = screen.query_one("#mcp-builtin-expose-tools", Checkbox)
            assert _checked(screen) == (() if box.value is saved else _UNSAVED), write
            assert box.value is saved


@pytest.mark.asyncio
@private_profile_test
async def test_an_agent_authority_whose_save_failed_is_unsaved(request):
    from textual.widgets import Select

    from Tests.UI.test_settings_personal_context import (
        _ProfileServiceStub,
        _ready_snapshot,
    )

    class Refusing(_ProfileServiceStub):
        def set_scope_authority(self, *_, **__):
            raise OSError("read-only")

    host = _settings_host()
    host.app_instance._personal_context_service = Refusing(_ready_snapshot())
    async with host.run_test(size=(160, 50)) as pilot:
        screen = await _open_settings(host, pilot)
        await _open_category(pilot, "personal-context")
        assert await _reads(pilot, screen, ())
        authority = screen.query_one("#personal-context-authority-0", Select)
        saved = authority.value
        authority.value = _other_value(authority)
        await pilot.pause()
        await _settle(pilot)
        assert authority.is_attached and authority.value != saved
        assert await _reads(pilot, screen, _UNSAVED)
        authority.value = saved
        await pilot.pause()
        assert await _reads(pilot, screen, ())


@pytest.mark.asyncio
@private_profile_test
async def test_a_panel_write_in_flight_is_unknown(request, monkeypatch):
    """The panels' own writers, held inside the config write: a built-in MCP
    flag with Tools & MCP showing, a splash setting after Splash was left."""
    import threading

    from tldw_chatbook.config import ConfigMutationResult
    from tldw_chatbook.UI.MCP_Modules import mcp_workbench
    from tldw_chatbook.Widgets import settings_splash_screen_viewer as splash

    release = threading.Event()

    def held(*_, **__):
        assert release.wait(30)
        return ConfigMutationResult(True, True, None)

    monkeypatch.setattr(mcp_workbench, "save_setting_to_cli_config", held)
    monkeypatch.setattr(splash, "apply_settings_mutation_to_cli_config", held)
    host = _settings_host()
    async with host.run_test(size=(211, 51)) as pilot:
        screen = await _open_settings(host, pilot)
        await _open_category(pilot, "splash_screen")
        box = screen.query_one("#settings-splash-enabled", Checkbox)
        box.value = not box.value
        try:
            await pilot.pause()
            assert _checked(screen) == _UNKNOWN
            await _open_category(pilot, "about", settle=False)
            assert _checked(screen) == _UNKNOWN
        finally:
            release.set()
        assert await _reads(pilot, screen, ())

        await _open_category(pilot, "tools")
        workbench = screen.query_one(mcp_workbench.MCPWorkbench)
        builtin = next(s for s in workbench._snapshots if s.source == "builtin")
        await workbench._select_server_key(builtin.server_key)
        await _settle(pilot)
        release.clear()
        box = screen.query_one("#mcp-builtin-expose-tools", Checkbox)
        box.value = not box.value
        try:
            await pilot.pause()
            await pilot.pause()
            assert _checked(screen) == _UNKNOWN
        finally:
            release.set()
        assert await _reads(pilot, screen, ())


@pytest.mark.asyncio
@private_profile_test
async def test_a_custom_model_id_counts_and_a_model_search_does_not(request):
    """The picker's field searches until Custom ID makes it the editor; an id
    the save refuses reaches neither the adapter nor a draft."""
    host = _settings_host()
    async with host.run_test(size=(180, 50)) as pilot:
        screen = await _open_settings(host, pilot)
        await _open_category(pilot, "providers-models")
        picker = screen.query_one("#settings-model-picker")
        field = screen.query_one("#model-search-picker-input", Input)
        adapter = screen.query_one("#settings-model-value", Input)
        field.value = "searched"
        assert await _reads(pilot, screen, ())
        picker.set_model_value(adapter.value)
        await pilot.pause()

        picker.toggle_custom_mode()
        assert await _reads(pilot, screen, ())
        field.value = "typed-id"
        answers = [_checked(screen)]
        for _ in range(3):
            await pilot.pause(0)
            answers.append(_checked(screen))
        assert () not in answers
        await pilot.pause()
        assert adapter.value == "typed-id"
        assert await _reads(pilot, screen, _UNSAVED)
        screen._settings_drafts.clear()  # as a save does
        assert await _reads(pilot, screen, ())
        field.value = "x"
        field.value = "typed-id"  # typed back before either edit was delivered
        assert _checked(screen) == _UNKNOWN


@pytest.mark.asyncio
@private_profile_test
async def test_a_custom_model_id_the_picker_refuses_counts(request):
    """With no default model it stages nothing, and the field still shows it."""
    host = _settings_host()
    host.app_instance.app_config["chat_defaults"] = {"provider": "openai", "model": ""}
    async with host.run_test(size=(180, 50)) as pilot:
        screen = await _open_settings(host, pilot)
        await _open_category(pilot, "providers-models")
        picker = screen.query_one("#settings-model-picker")
        field = screen.query_one("#model-search-picker-input", Input)
        assert screen.query_one("#settings-model-value", Input).value == ""
        picker.toggle_custom_mode()
        assert await _reads(pilot, screen, ())
        field.value = "bad \u202e id"
        await pilot.pause()
        await pilot.pause()
        assert picker.custom_mode and not screen._settings_drafts
        assert await _reads(pilot, screen, _UNSAVED)
        field.value = ""
        assert await _reads(pilot, screen, ())


#: Each speech provider, and a field of its own with another valid value.
_SPEECH_EDITS = {
    "audio_cpp": ("synthesis-timeout-seconds", "321"),
    "openai": ("organization-id", "org-x"),
    "elevenlabs": ("stability", "0.6"),
    "kokoro": ("max-tokens", "600"),
    "chatterbox": ("chunk-size", "2048"),
    "higgs": ("temperature", "0.5"),
    "alltalk": ("server-url", "http://127.0.0.1:7999"),
    "omnivoice": ("num-steps", "20"),
}


async def _speech_answers(pilot, screen, unsaved, note):
    """The check, the panel, the count line, the rail and the quit guard agree."""
    from Tests.UI.test_settings_category_sweep import _wait_for
    from tldw_chatbook.state.settings_config_models import SettingsCategoryId
    from tldw_chatbook.UI.Settings_Modules.settings_quit_guard import (
        unsaved_settings_titles,
    )

    category = SettingsCategoryId.SPEECH_TTS
    assert await _reads(pilot, screen, _UNSAVED if unsaved else ()), note
    assert await _wait_for(
        pilot, lambda: screen._category_has_unsaved_changes(category) is unsaved
    ), note
    assert ("Speech & TTS" in unsaved_settings_titles(screen)) is unsaved, note
    line = screen._category_state_banner_text(category)
    assert ("1 unsaved" in line) is unsaved, (note, line)
    for panel in screen.query("#settings-speech-tts-panel"):
        assert panel.has_unsaved_changes() is unsaved, note


def _kept_settings(screen):
    """What the check says of this visit once Settings is left."""
    from tldw_chatbook.Backup_Recovery.unsaved_editors import probe_unsaved_editors
    from tldw_chatbook.UI.Navigation.screen_state_store import (
        RuntimeIdentity,
        ScreenStateStore,
    )

    store = ScreenStateStore()
    store.save("settings", screen.save_state(), RuntimeIdentity("local"))
    issues = probe_unsaved_editors(screen_state_store=store)
    return tuple((issue.label, issue.reason) for issue in issues)


@pytest.mark.asyncio
@pytest.mark.parametrize("group", range(2))
@private_profile_test
async def test_speech_is_unsaved_only_while_a_field_differs(
    request, monkeypatch, group
):
    """Each provider, as the saved default and as the one viewed: untouched,
    edited, reverted and saved. Its fields hold numbers as Input text."""
    from textual.widgets import Select

    from tldw_chatbook.Event_Handlers.STTS_Events.stts_events import (
        STTSSettingsSaveResult,
    )
    from tldw_chatbook.UI.Screens import settings_screen
    from tldw_chatbook.UI.Speech.settings_speech_tts import (
        GLOBAL_TTS_PROVIDER_FIELD_IDS,
    )

    assert set(_SPEECH_EDITS) == set(GLOBAL_TTS_PROVIDER_FIELD_IDS)
    load = settings_screen.load_global_speech_tts_state
    default = "openai"
    monkeypatch.setattr(
        settings_screen,
        "load_global_speech_tts_state",
        lambda _config: load(
            {"COMPREHENSIVE_CONFIG_RAW": {"app_tts": {"default_provider": default}}},
            environment={},
        ),
    )
    saved = ("Retained Settings", "needs-user-save-discard")
    host = _settings_host()
    async with host.run_test(size=(180, 50)) as pilot:
        screen = await _open_settings(host, pilot)
        screen._speech_tts_leave_bypass = True

        async def open_speech():
            await _open_category(pilot, "about")
            screen._clear_speech_tts_draft_cache()
            screen._speech_tts_configure_provider = None
            await _open_category(pilot, "speech-tts")
            return screen.query_one("#settings-speech-tts-panel")

        async def edit():
            field = screen.query_one(f"#settings-speech-{provider}-{name}", Input)
            assert field.value != value
            field.value = value
            # Left before its message was handled: no draft has heard of it.
            assert saved in _kept_settings(screen), note
            await _speech_answers(pilot, screen, True, f"{note} edited")
            assert saved in _kept_settings(screen), note

        for provider, (name, value) in list(_SPEECH_EDITS.items())[group::2]:
            for default in (provider, "openai"):
                note = f"{provider}, default {default}"
                panel = await open_speech()
                if panel.configure_provider != provider:
                    screen.query_one(
                        "#settings-speech-configure-provider", Select
                    ).value = provider
                    await pilot.pause()
                    await _settle(pilot)
                assert panel.configure_provider == provider
                await _speech_answers(pilot, screen, False, note)
                assert _kept_settings(screen) == (), note

                await edit()
                await panel.revert_to_saved()
                await _settle(pilot)
                await _speech_answers(pilot, screen, False, f"{note} reverted")
                assert _kept_settings(screen) == (), note

                await edit()
                request_id = panel.request_save()
                assert request_id is not None, (note, panel.result_text)
                panel.receive_stts_settings_save_result(
                    STTSSettingsSaveResult(
                        request_id=request_id,
                        persisted=True,
                        provider_statuses={provider: "applied"},
                        provider_configuration_revisions={provider: 2},
                        provider_runtime_revisions={provider: 2},
                    )
                )
                await pilot.pause()
                await _settle(pilot)
                await _speech_answers(pilot, screen, False, f"{note} saved")
                assert _kept_settings(screen) == (), note
                await _open_category(pilot, "about")
                await _speech_answers(pilot, screen, False, f"{note} saved, left")


@pytest.mark.asyncio
@private_profile_test
async def test_speech_is_clean_untouched_when_its_default_could_not_be_saved(
    request, monkeypatch
):
    """Pocket-tts reads replies as WAV only, so Save refuses the MP3 default;
    nobody typed it."""
    from textual.widgets import Select

    from tldw_chatbook.UI.Screens import settings_screen

    load = settings_screen.load_global_speech_tts_state
    app_tts = {"OPENAI_BASE_URL": "http://127.0.0.1:8000/tts"}
    monkeypatch.setattr(
        settings_screen,
        "load_global_speech_tts_state",
        lambda _config: load(
            {"COMPREHENSIVE_CONFIG_RAW": {"app_tts": app_tts}}, environment={}
        ),
    )
    host = _settings_host()
    async with host.run_test(size=(180, 50)) as pilot:
        screen = await _open_settings(host, pilot)
        await _open_category(pilot, "speech-tts")
        panel = screen.query_one("#settings-speech-tts-panel")
        screen.query_one("#settings-speech-configure-provider", Select).value = "kokoro"
        await pilot.pause()
        await _settle(pilot)
        assert panel.configure_provider == "kokoro"
        await _speech_answers(pilot, screen, False, "untouched")
        assert _kept_settings(screen) == ()


# --- Settings panels that own their edits (TASK-41049) -------------------
# SettingsScreen asks each for its own answer; nothing stages these edits.


def _panel_host(panel):
    from textual.app import App

    class Host(App[None]):
        def compose(self):
            yield panel

    return Host()


@pytest.mark.asyncio
async def test_agents_panel_forms_count_until_saved_or_reloaded(tmp_path):
    from textual.widgets import Button, Input, Select

    from tldw_chatbook.Widgets.settings_agents_panel import AgentsSettingsPanel

    database = owned_agent_runs_db(tmp_path / "agent_runs.db", client_id="test")
    panel = AgentsSettingsPanel(app_instance=None, runs_db=database)
    try:
        async with _panel_host(panel).run_test(size=(160, 50)) as pilot:
            await pilot.pause(0.2)
            assert panel.has_unsaved_editor_state() is False
            name = panel.query_one("#agents-name-input", Input)
            name.value = "reader"
            assert panel.has_unsaved_editor_state() is True
            panel.query_one("#agents-new-button", Button).press()
            await pilot.pause(0.1)
            assert panel.has_unsaved_editor_state() is False
            panel.query_one("#agents-load-preset-button", Button).press()
            await pilot.pause(0.1)
            assert panel.has_unsaved_editor_state() is True  # not created yet
            panel.query_one("#agents-save-button", Button).press()
            await pilot.pause(0.3)
            assert panel.has_unsaved_editor_state() is False
            panel.query_one("#agents-default-model-input", Input).value = "m"
            assert panel.has_unsaved_editor_state() is True
            panel._load_routing_controls()
            assert panel.has_unsaved_editor_state() is False
            focus = panel.query_one("#agents-review-focus", Input)
            focus.value = "security"
            assert panel.has_unsaved_editor_state() is True
            row = database.list_agent_definitions()[0]["id"]
            panel.query_one("#agents-review-preset", Select).value = row
            # Apply with no reviewer row in the team puts it nowhere.
            panel.query_one("#agents-review-apply", Button).press()
            await pilot.pause(0.2)
            assert panel._review_team == panel._saved_review_team
            assert panel.has_unsaved_editor_state() is True
            panel.query_one("#agents-review-add", Button).press()
            await pilot.pause(0.2)
            assert panel._review_team.reviewers
            assert panel.has_unsaved_editor_state() is True  # in the team, unsaved
            panel.query_one("#agents-review-cancel", Button).press()
            await pilot.pause(0.2)
            assert panel.has_unsaved_editor_state() is False
            panel._saved_forms.pop("routing")
            with pytest.raises(KeyError):  # not loaded: the check says unknown
                panel.has_unsaved_editor_state()
    finally:
        database.close()


@pytest.mark.asyncio
@private_profile_test
async def test_splash_fields_count_until_enter_saves_them(request, monkeypatch):
    from textual.widgets import Input

    from tldw_chatbook.config import ConfigMutationResult
    from tldw_chatbook.Widgets import settings_splash_screen_viewer as module

    monkeypatch.setattr(
        module,
        "apply_settings_mutation_to_cli_config",
        lambda _sections: ConfigMutationResult(True, True, None),
    )
    viewer = module.SettingsSplashScreenViewer()
    async with _panel_host(viewer).run_test(size=(160, 50)) as pilot:
        await pilot.pause(0.2)
        assert viewer.has_unsaved_editor_state() is False
        duration = viewer.query_one("#settings-splash-duration", Input)
        duration.value = "4.5"
        assert viewer.has_unsaved_editor_state() is True
        await duration.action_submit()
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        assert viewer.has_unsaved_editor_state() is False
        viewer._pending_values["duration"] = 1.0
        with pytest.raises(TypeError):
            viewer.has_unsaved_editor_state()


@pytest.mark.asyncio
@private_profile_test
async def test_a_whole_number_splash_duration_is_clean(request, monkeypatch):
    """``duration = 3`` in config.toml: Enter on the field shows 3.0 for it."""
    from tldw_chatbook.Widgets import settings_splash_screen_viewer as module

    monkeypatch.setattr(
        module,
        "get_cli_setting",
        lambda _section, key, default: 3 if key == "duration" else default,
    )
    viewer = module.SettingsSplashScreenViewer()
    async with _panel_host(viewer).run_test(size=(160, 50)) as pilot:
        await pilot.pause(0.2)
        duration = viewer.query_one("#settings-splash-duration", Input)
        assert duration.value == "3"
        assert viewer.has_unsaved_editor_state() is False
        for _ in range(2):
            await duration.action_submit()
            await pilot.pause()
            assert viewer.has_unsaved_editor_state() is False
        duration.value = "4"
        assert viewer.has_unsaved_editor_state() is True


@pytest.mark.asyncio
async def test_project_index_choices_count_until_applied():
    from textual.widgets import Input

    from tldw_chatbook.Widgets.Settings_Widgets.project_index_binding_card import (
        ProjectIndexBindingCard,
    )

    card = ProjectIndexBindingCard(
        "binding", workspace_id="workspace", root="/synthetic", available=False
    )
    card.reload_status = lambda: None
    async with _panel_host(card).run_test() as pilot:
        await pilot.pause()
        assert card.has_unsaved_editor_state() is False
        prefixes = card.query_one(".project-index-prefixes", Input)
        original_prefixes = prefixes.value
        prefixes.value = "src"
        assert card.has_unsaved_editor_state() is True
        prefixes.value = original_prefixes
        assert card.has_unsaved_editor_state() is False
        semantic_model = card.query_one(".project-semantic-model", Input)
        semantic_model.value = "openai/text-embedding-3-large"
        assert card.has_unsaved_editor_state() is True


@pytest.mark.asyncio
async def test_mcp_tool_root_counts_until_saved():
    from textual.widgets import Input

    from tldw_chatbook.UI.MCP_Modules.mcp_tools_mode import MCPToolsMode

    mode = MCPToolsMode()
    async with _panel_host(mode).run_test(size=(160, 50)) as pilot:
        await pilot.pause()
        mode.update_local_config(enabled=True, workspace_root="/root", visible=True)
        assert mode.has_unsaved_editor_state() is False
        mode.query_one("#mcp-tools-workspace-root", Input).value = "/elsewhere"
        assert mode.has_unsaved_editor_state() is True
        mode._workspace_root_pending = True
        with pytest.raises(TypeError):
            mode.has_unsaved_editor_state()


@pytest.mark.asyncio
@private_profile_test
async def test_theme_and_hooks_fields_count_before_their_handlers_run(request):
    from textual.widgets import Checkbox, Input

    host = _settings_host()
    async with host.run_test(size=(160, 50)) as pilot:
        screen = await _open_settings(host, pilot)
        await _open_category(pilot, "theme")
        colour = screen.query_one("#settings-theme-color-primary", Input)
        saved, colour.value = colour.value, "#zzz"  # refused: no palette change
        await pilot.pause()
        assert screen.theme_editor_modified is False
        assert _checked(screen) == _UNSAVED
        colour.value = saved
        await pilot.pause()
        assert _checked(screen) == ()

        await _open_category(pilot, "hooks")
        box = screen.query_one("#settings-hooks-enabled", Checkbox)
        box.value = not box.value
        assert _checked(screen) == _UNSAVED
        box.value = not box.value
        await pilot.pause()
        assert _checked(screen) == ()

        await _open_category(pilot, "personal-context")
        assert _checked(screen) == ()
        panel = screen.query_one("#personal-context-settings-panel")
        panel.set_reactive(type(panel).editor_mode, "add")
        assert _checked(screen) == _UNKNOWN


@pytest.mark.asyncio
@private_profile_test
async def test_workspace_card_forms_and_picks_count_until_applied(request):
    from textual.widgets import Button, Input, TextArea

    from Tests.UI.test_destination_shells import _wait_for_selector

    host = _settings_host()
    async with host.run_test(size=(180, 50)) as pilot:
        screen = await _open_settings(host, pilot)
        workspace = screen.app_instance.workspace_registry_service.create_workspace(
            workspace_id="client-x", name="Client X"
        )
        await _open_category(pilot, "workspaces")
        screen.query_one(
            f"#settings-workspace-row-{workspace.workspace_id}", Button
        ).press()
        await _wait_for_selector(screen, pilot, "#settings-workspace-rename-input")
        await _settle(pilot)
        assert _checked(screen) == ()
        for name, text in (("rename-input", "Client Y"), ("folder-path", "~/x")):
            field = screen.query_one(f"#settings-workspace-{name}", Input)
            opened, field.value = field.value, text
            await pilot.pause()
            assert _checked(screen) == _UNSAVED, name
            field.value = opened
            await pilot.pause()
            assert _checked(screen) == (), name

        description = screen.query_one("#settings-workspace-description", TextArea)
        description.text = "Their work"
        await pilot.pause()
        assert _checked(screen) == _UNSAVED
        description.text = ""
        await pilot.pause()
        assert _checked(screen) == ()
        # Saving either field makes it what the card opened with.
        for selector, attribute, text in (
            ("#settings-workspace-rename-input", "value", "Client Z"),
            ("#settings-workspace-description", "text", "Their work"),
        ):
            setattr(screen.query_one(selector), attribute, text)
            await pilot.pause()
            assert await _reads(pilot, screen, _UNSAVED), text
            screen.query_one("#settings-workspace-rename-apply", Button).press()
            assert await _reads(pilot, screen, ()), text
        saved = screen.app_instance.workspace_registry_service.get_workspace("client-x")
        assert (saved.name, saved.description) == ("Client Z", "Their work")
        reopened = screen.query_one("#settings-workspace-description", TextArea)
        assert reopened.text == "Their work"
        screen._settings_workspace_assistant_pending = {"persona_id": "p"}
        assert _checked(screen) == _UNSAVED


#: Settings controls that write at once, so a delivered edit is already saved
#: (or in flight); the rest of a pane's controls keep theirs until a Save.
_SETTINGS_INSTANT = (
    "settings-mc-*",
    "settings-model-catalog-*",
    "settings-session-summary-enabled",
    "settings-permission-summary-*",
    "settings-console-show-model-thinking",
    "settings-console-status-row-position-toggle",
    "settings-console-remote-images-toggle",
    "settings-splash-default-select",
    "settings-splash-enabled",
    "settings-splash-show-progress",
    "settings-splash-skip-on-keypress",
    "settings-dreams-provider",
    "mcp-builtin-*",
)

#: Controls outside the drafts with a save of their own: Enter (None) or a button.
_SETTINGS_OWN_SAVE = {
    "settings-dreams-model": None,
    "settings-dreams-region": None,
    "settings-session-summary-duration": None,
    "settings-splash-duration": None,
    "settings-splash-animation-speed": None,
    "mcp-tools-workspace-root": "#mcp-tools-workspace-save",
}


def _other_value(control):
    """A value the control does not show, or None when it offers no other."""
    from textual.widgets import Input, Select, TextArea

    if isinstance(control, TextArea):
        return control.text + "z"
    if isinstance(control, Select):
        values = [value for _label, value in control._options]
        return next(
            (v for v in reversed(values) if v not in (control.value, Select.NULL)), None
        )
    if isinstance(control, Input):
        if control.value == "7":
            return "8"
        return "7" if control.restrict else control.value + "7"
    return not control.value


@pytest.mark.asyncio
@pytest.mark.parametrize("group", range(6))
@private_profile_test
async def test_no_edited_settings_control_reads_clean(request, group, tmp_path):
    """Every enabled control in every pane: its edit is never clean before its
    handler runs, nor after, unless it is one that writes at once; one that
    writes at once, or by a button or Enter of its own, ends clean. A control
    matched by a staged row that nothing stages fails here."""
    from fnmatch import fnmatchcase

    from textual.widgets import Button, SelectionList, TextArea

    from Tests.UI.test_settings_category_sweep import _wait_for
    from tldw_chatbook.state.settings_config_models import SettingsCategoryId
    from tldw_chatbook.UI.Settings_Modules.unsaved_state import EDITABLE, PANES

    def answer():
        try:
            return screen.has_unsaved_editor_state()
        except TypeError as error:
            return error

    def clean():
        return answer() is False

    def write(control, value):
        if isinstance(control, TextArea):
            control.text = value
        else:
            control.value = value

    async def reset():
        """Every edit gone: drafts, kept sessions and the pane itself."""
        screen._settings_drafts.clear()
        screen._category_panel_states.clear()
        screen._speech_tts_draft_snapshot = screen._speech_tts_draft_state = None
        screen._speech_tts_original_state = None
        screen._web_search_settings = screen._advanced_config_settings = None
        loaded = screen._snapshot_preferences_loaded
        if loaded is not None:
            screen._snapshot_preferences_raw = (loaded.enabled, str(loaded.keep_count))
        await _open_category(pilot, "about")
        await _open_category(pilot, category.value)

    failures = []
    host = _settings_host()
    async with host.run_test(size=(211, 44)) as pilot:
        screen = await _open_settings(host, pilot)
        screen._speech_tts_leave_bypass = screen._theme_leave_bypass = True
        for category in list(SettingsCategoryId)[group::6]:
            await _open_category(pilot, category.value)
            views = (*PANES[category].view, "settings-category-search")
            names = [
                control.id
                for control in screen.query("#settings-detail-pane *").results(EDITABLE)
                if control.id
                and not control.disabled
                and not isinstance(control, SelectionList)
                and not any(fnmatchcase(control.id, view) for view in views)
            ]
            # The catalog has a pair per provider, all alike.
            for name in [n for n in names if "settings-mc-" not in n or "openai" in n]:
                found = screen.query(f"#{name}")
                if not found or found.first().disabled:
                    continue
                # Any message on its way to the screen reads unknown for a turn.
                if not await _wait_for(pilot, clean):
                    failures.append(f"{category}: {name} began as {answer()!r}")
                    await reset()
                    break
                control = found.first()
                value = _other_value(control)
                if name == "mcp-tools-workspace-root":
                    value = str(tmp_path)  # its save refuses a folder that is not there
                if value is None:
                    continue
                shown = control.text if isinstance(control, TextArea) else control.value
                write(control, value)
                if clean():
                    failures.append(f"{category}: {name} before its handler")
                await pilot.pause()
                instant = any(fnmatchcase(name, p) for p in _SETTINGS_INSTANT)
                # Network keeps a CA path only with Custom CA chosen.
                if not instant and clean() and name != "settings-network-ca-path":
                    failures.append(f"{category}: {name} after its handler")
                if host.screen is not screen:  # a dialog the choice opened
                    await host.pop_screen()
                if name in _SETTINGS_OWN_SAVE:
                    if _SETTINGS_OWN_SAVE[name]:
                        screen.query_one(_SETTINGS_OWN_SAVE[name], Button).press()
                    else:
                        await control.action_submit()
                    await pilot.pause()
                    await _settle(pilot)
                if instant or name in _SETTINGS_OWN_SAVE:
                    if not await _wait_for(pilot, clean):
                        failures.append(f"{category}: {name} saved: {answer()!r}")
                if control.is_attached:
                    write(control, shown)  # typed back is no edit either
                await pilot.pause()
                await _settle(pilot)
                if not clean():
                    await reset()
    assert not failures, "\n".join(failures)
