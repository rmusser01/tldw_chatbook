"""Ctrl+S's refusals and exclusions, boot-free (TASK-34000.40 N-33, review M-5).

ADR-299 rule (c): where an editor's Save is held, Ctrl+S says why AT the
editor and moves no focus. The Pilot files (``test_library_ctrl_s_saves_in_
every_editor*.py``) drive the common paths on the real app; these pin the
branches a real boot reaches only slowly or by racing -- the prompt and skill
conflict banners, the skill's armed-delete and busy refusals, the Folder files
error and folder-change answers, the Media forms' busy answers, and the Prompt
block editor's own Ctrl+S, which the Library target must not claim -- and,
from review R1, the Notes conflict reveal (N-4), the refusal line's release
(N-2), the explicit-only clean answer (N-3) and the analysis guard's reset
(N-6). Each one binds the REAL method to a fake that holds only the state it
reads.
"""

from __future__ import annotations

import asyncio
from types import MethodType, SimpleNamespace

# Stubs first: they register the optional modules the app imports below probe.
import Tests.UI._optional_module_stubs  # noqa: F401
import tldw_chatbook.app  # noqa: F401  -- collection-time import (lessons-testing-evidence: Tests/UI RecoveryRequired at setup)
from tldw_chatbook.Library.library_notes_session import (
    NoteFlushOutcomeKind,
    NoteSaveOutcome,
    NoteSaveOutcomeKind,
)
from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_SKILLS
from tldw_chatbook.UI.Library_Modules.library_media_controller import (
    LibraryMediaController,
)
from tldw_chatbook.UI.Library_Modules.library_media_state import LibraryMediaState
from tldw_chatbook.UI.Library_Modules.library_notes_controller import (
    LibraryNotesController,
)
from tldw_chatbook.UI.Library_Modules.library_prompts_controller import (
    LibraryPromptsController,
)
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
    LibraryFileNotesWorkspace,
)

BUSY = "Save unavailable — wait for the current update to finish."
NO_CHANGES = "Saved — no changes."


class _Banner:
    """A conflict banner that records being brought into view."""

    def __init__(self) -> None:
        self.reveals: list[dict] = []

    def scroll_visible(self, **kwargs) -> None:
        self.reveals.append(kwargs)


def _save_target(pane_ids: list[str], *, prompt_active: bool) -> str | None:
    focused = SimpleNamespace(id="prompt-block-content-legacy-user-1")
    focused.ancestors_with_self = [focused] + [SimpleNamespace(id=i) for i in pane_ids]
    fake = SimpleNamespace(
        focused=focused,
        _file_notes_active=lambda: False,
        _media_state=SimpleNamespace(editing=False, editing_analysis=False),
        _library_skill_editor_active=lambda: False,
        _library_prompt_editor_active=lambda: prompt_active,
        check_action=lambda _action, _params: False,
    )
    fake._library_focus_within = MethodType(LibraryScreen._library_focus_within, fake)
    return LibraryScreen._library_editor_save_target(fake)


def test_the_prompt_block_editor_keeps_its_own_ctrl_s():
    """Advanced mode embeds ``PromptBlockEditor``, whose own ``ctrl+s`` opens
    its "Save…" menu and wins the focus chain; the Library target must not
    claim focus inside it, or the footer and F1 would promise a save the key
    never makes there."""
    assert _save_target(["library-prompt-work-pane"], prompt_active=True) == "prompt"
    assert (
        _save_target(
            ["library-prompt-block-editor", "library-prompt-work-pane"],
            prompt_active=True,
        )
        is None
    )


def _prompt_fake(*, refusal: str, save_shown: bool):
    banner = _Banner()
    painted: list[tuple[str, bool]] = []
    saves: list[bool] = []
    fake = SimpleNamespace(
        query_one=lambda _selector, _type=None: SimpleNamespace(display=save_shown),
        query=lambda selector: [banner]
        if selector == "#library-prompt-conflict-copy"
        else [],
        _library_prompt_save_key_refusal=lambda: refusal,
        _update_library_prompt_status_static=lambda text, reveal=False: painted.append(
            (text, reveal)
        ),
        _save_library_prompt_from_editor=lambda reveal_receipt=False: saves.append(
            reveal_receipt
        ),
    )
    LibraryPromptsController._save_library_prompt_from_key(fake)
    return banner.reveals, painted, saves


def test_the_prompt_keys_answers_at_the_editor():
    reveals, painted, saves = _prompt_fake(refusal="conflict", save_shown=False)
    assert (reveals, painted, saves) == ([{"animate": False}], [], [])
    reveals, painted, saves = _prompt_fake(refusal=BUSY, save_shown=True)
    assert (reveals, painted, saves) == ([], [(BUSY, True)], [])
    reveals, painted, saves = _prompt_fake(refusal="", save_shown=False)
    assert (reveals, painted, saves) == ([], [(NO_CHANGES, True)], [])
    reveals, painted, saves = _prompt_fake(refusal="", save_shown=True)
    assert (reveals, painted, saves) == ([], [], [True])


def _skill_fake(**state):
    banner = _Banner()
    painted: list[str] = []
    saves: list[bool] = []
    skills_state = SimpleNamespace(
        view="editor",
        dirty=state.get("dirty", True),
        selected_skill_name="demo",
        conflict=state.get("conflict", False),
        confirming_delete=state.get("confirming_delete", False),
        mutation_in_flight=state.get("mutation_in_flight", False),
        # ``LibrarySkillsState.editor_state``: the open skill's editor state.
        editor_state=state.get("editor_state"),
    )
    fake = SimpleNamespace(
        _skills_state=skills_state,
        _library_selected_row_id=LIBRARY_ROW_BROWSE_SKILLS,
        query=lambda selector: [banner]
        if selector == "#library-skill-conflict-copy"
        else [],
        _update_library_skill_status_static=painted.append,
        action_library_skill_save=lambda: saves.append(True),
    )
    for name in (
        "_library_skill_editor_active",
        "_library_skill_save_available",
        "_library_skill_save_key_refusal",
    ):
        setattr(fake, name, MethodType(getattr(LibraryScreen, name), fake))
    LibraryScreen._save_library_skill_from_key(fake)
    return banner.reveals, painted, saves


def test_the_skill_keys_answers_at_the_editor():
    assert _skill_fake(conflict=True) == ([{"animate": False}], [], [])
    assert _skill_fake(confirming_delete=True) == (
        [],
        ["Save unavailable — finish or cancel the delete first."],
        [],
    )
    assert _skill_fake(mutation_in_flight=True) == ([], [BUSY], [])
    assert _skill_fake(dirty=False) == ([], [NO_CHANGES], [])
    assert _skill_fake() == ([], [], [True])
    # PR #3423 review m-6: a plugin-owned skill is read-only package
    # content -- the key says so, never "no changes" (mounted in
    # ``test_library_ctrl_s_plugin_owned_skill.py``).
    assert _skill_fake(
        dirty=False, editor_state=SimpleNamespace(plugin_owned=True)
    ) == ([], ["Save unavailable — this skill is read-only plugin content."], [])


def _report(state: str, *, before: str, ok: bool, transitioning: bool = False) -> list:
    said: list[str] = []
    fake = SimpleNamespace(
        _save_state=state,
        _root_transitioning=transitioning,
        _path_transitioning=False,
        _set_action_status=said.append,
    )
    LibraryFileNotesWorkspace.report_key_save(fake, before, ok)
    return said


def test_the_folder_files_key_reports_every_outcome():
    assert _report("saved", before="dirty", ok=True) == ["Saved."]
    assert _report("saved", before="saved", ok=True) == [NO_CHANGES]
    assert _report("conflict", before="dirty", ok=False) == [
        "Save refused — resolve the conflict below."
    ]
    assert _report("error", before="dirty", ok=False) == [
        "Save refused — the last save failed; your draft is kept."
    ]
    # Review M-4: a folder change under way used to refuse in silence.
    assert _report("dirty", before="dirty", ok=False, transitioning=True) == [
        "Save refused — the folder is changing; try again in a moment."
    ]


def test_the_folder_files_refusal_is_a_marker_never_the_raw_state():
    """Final review m-2: ``_library_editor_save_refusal("file_notes")`` is
    read for truth only, so it answers a constant -- never the workspace's
    raw ``"conflict"``/``"error"`` state string, which is not a sentence
    (``report_key_save`` owns the words). A clean or dirty draft refuses
    nothing. RED at 29d2272b95: the raw state came back."""

    def refusal(save_state):
        workspace = None if save_state is None else SimpleNamespace(save_state=save_state)
        fake = SimpleNamespace(
            _notes_state=SimpleNamespace(file_notes_workspace=workspace)
        )
        return LibraryScreen._library_editor_save_refusal(fake, "file_notes")

    for state in ("conflict", "error"):
        answer = refusal(state)
        assert answer, state
        assert answer != state, answer
    from tldw_chatbook.Library.library_shell_state import (
        LIBRARY_FILE_NOTES_SAVE_REFUSED,
    )

    assert refusal("conflict") == refusal("error") == LIBRARY_FILE_NOTES_SAVE_REFUSED
    assert refusal("dirty") == ""
    assert refusal("saved") == ""
    assert refusal(None) == ""


def test_the_media_forms_refuse_out_loud_and_drop_the_chip():
    """Review M-4 / I-3: the metadata form during another Media change, and
    the analysis form during its own save, say so on the form and are not
    chipped."""
    shown: list[tuple[str, str]] = []
    viewer = SimpleNamespace(show_form_status=lambda form, text: shown.append((form, text)))
    fake = SimpleNamespace(
        _media_state=SimpleNamespace(bulk_delete_in_flight=True, saving_analysis=object()),
        _mounted_library_media_viewer=lambda: viewer,
    )
    LibraryMediaController._save_library_media_edit_from_form(fake)
    assert shown == [("edit", "Media change in progress.")]
    refusal = LibraryScreen._library_editor_save_refusal
    assert refusal(fake, "media_edit") == "Media change in progress."
    assert refusal(fake, "media_analysis") == "Already saving."
    fake._media_state.bulk_delete_in_flight = False
    fake._media_state.saving_analysis = None
    assert refusal(fake, "media_edit") == ""
    assert refusal(fake, "media_analysis") == ""


class _Recorder(list):
    """Calls, in order; a callable stand-in for one screen seam."""

    def __call__(self, *args, **kwargs):
        self.append((args, kwargs))


def test_a_notes_conflict_refusal_reveals_the_callout_in_place():
    """Review R1 N-4 (M-3): Ctrl+S in a conflicted note says why on the
    status line, scrolls the conflict callout into view, moves no focus and
    raises no toast; the Delete confirm's refusal reveals nothing."""
    for in_conflict, refusal in (
        (True, "Save locked — resolve the note conflict below."),
        (False, "Save locked — finish or cancel the destructive action."),
    ):
        banner = _Banner()
        focused = object()
        toasts, presented = _Recorder(), _Recorder()
        fake = SimpleNamespace(
            focused=focused,
            _library_note_save_refusal=lambda refusal=refusal: refusal,
            _notes_state=SimpleNamespace(shortcut_status=""),
            _apply_library_note_presentation_state=presented,
            _library_note_session=SimpleNamespace(
                snapshot=SimpleNamespace(in_conflict=in_conflict)
            ),
            query=lambda selector, banner=banner: [banner]
            if selector == "#library-note-conflict-copy"
            else [],
            notify=toasts,
            _show_library_note_shortcut_refusal=toasts,
        )
        asyncio.run(LibraryScreen.action_library_notes_save(fake))
        assert fake._notes_state.shortcut_status == refusal
        assert len(presented) == 1
        assert banner.reveals == ([{"animate": False}] if in_conflict else [])
        assert fake.focused is focused
        assert toasts == [], toasts


def test_the_media_change_refusal_line_clears_when_the_interlock_releases():
    """Review R1 N-2: "Media change in progress." under the metadata form
    goes when the interlock it named is released -- and the form's Ctrl+S
    is no longer refused."""
    shown: list[tuple[str, str]] = []
    viewer = SimpleNamespace(show_form_status=lambda form, text: shown.append((form, text)))
    state = SimpleNamespace(
        mutation_scope=None,
        mutation_authority=None,
        lifecycle_generation=0,
        bulk_delete_in_flight=True,
        saving_analysis=None,
    )
    fake = SimpleNamespace(
        _media_state=state,
        _mounted_library_media_viewer=lambda: viewer,
        _sync_library_media_browse_state=lambda *_args: None,
    )
    assert LibraryScreen._library_editor_save_refusal(fake, "media_edit")
    LibraryMediaController._complete_library_media_mutation(fake)
    assert state.bulk_delete_in_flight is False
    assert shown == [("edit", "")], shown
    assert LibraryScreen._library_editor_save_refusal(fake, "media_edit") == ""


def _note_outcome_fake():
    presented: list[str] = []
    fake = SimpleNamespace(
        _library_note_session=SimpleNamespace(snapshot=SimpleNamespace(note_id="n-1")),
        _selected_note_id="n-1",
        _library_note_shortcut_status="",
        _apply_library_note_saved_presentation=lambda _outcome: None,
        is_mounted=True,
    )
    fake._apply_library_note_presentation_state = lambda: presented.append(
        fake._library_note_shortcut_status
    )
    return fake, presented


def test_only_an_explicit_note_save_answers_no_changes():
    """Review R1 N-3: an autosave can reach ACKNOWLEDGED only by racing a
    save that already landed (``mutate`` marks every change dirty, so a
    type-then-undo is a new revision and autosave writes it); that autosave
    says nothing. A Save press or Ctrl+S on a clean note answers."""
    ack = NoteSaveOutcome(
        NoteSaveOutcomeKind.ACKNOWLEDGED, note_id="n-1", message=NO_CHANGES
    )
    fake, presented = _note_outcome_fake()
    LibraryNotesController._apply_library_note_save_outcome(fake, ack)
    assert (fake._library_note_shortcut_status, presented) == ("", [])
    fake, presented = _note_outcome_fake()
    LibraryNotesController._apply_library_note_save_outcome(fake, ack, explicit=True)
    assert (fake._library_note_shortcut_status, presented) == (NO_CHANGES, [NO_CHANGES])


async def test_the_note_save_worker_tells_the_outcome_who_asked():
    """Review R1 N-3: the one save worker passes ``explicit`` through, so
    the autosave's clean outcome is presented without the clean answer."""
    ack = NoteSaveOutcome(NoteSaveOutcomeKind.ACKNOWLEDGED, note_id="n-1")
    asked: list[object] = []

    async def request_save(*, explicit):
        return ack

    fake = SimpleNamespace(
        _notes_state=SimpleNamespace(
            autosave_generation=3,
            view="editor",
            selected_note_id="n-1",
            shortcut_status="",
            autosave_state="idle",
            autosave_burst=None,
        ),
        _library_note_session=SimpleNamespace(
            snapshot=SimpleNamespace(note_id="n-1", body="b"),
            request_save=request_save,
        ),
        _update_library_note_meta_static=lambda content: None,
        _apply_library_note_save_outcome=lambda _outcome, **kw: asked.append(
            kw.get("explicit")
        ),
    )
    await LibraryScreen._save_library_note(fake, explicit=False, autosave_generation=3)
    await LibraryScreen._save_library_note(fake, explicit=True)
    assert asked == [False, True]


def test_a_reader_reset_never_strands_the_analysis_save_guard():
    """Review R1 N-6: a save worker cancelled before its first step never
    runs its ``finally``; every reset of the analysis form resets the guard
    too, so later analysis Saves are not all refused "Already saving."."""
    state = LibraryMediaState()
    state.editing_analysis = True
    state.saving_analysis = object()
    fake = SimpleNamespace(_media_state=state, _close_library_media_find=lambda: None)
    LibraryMediaController._reset_library_media_reader_to_no_selection(fake)
    assert not state.saving_analysis
    assert LibraryScreen._library_editor_save_refusal(fake, "media_analysis") == ""

    discard = SimpleNamespace(
        _library_media_editing_analysis=True,
        _library_media_analysis_draft="draft",
        _library_media_saving_analysis=object(),
        _sync_library_media_viewer_or_recompose=lambda: None,
        # TASK-34000.32 (L-07): Cancel names its focus target (the opener).
        _library_media_form_opener=lambda _kind: "#library-media-analysis-edit",
        _sync_library_media_viewer_focusing=lambda _selector: None,
    )
    LibraryMediaController.handle_library_media_analysis_cancel(
        discard, SimpleNamespace(stop=lambda: None)
    )
    assert not discard._library_media_saving_analysis


async def test_an_older_analysis_save_never_clears_a_newer_saves_guard():
    """Review R2 N2-2: the guard is the token of the save that holds it. Save
    A starts; Discard resets the form (N-6) and its guard; save B starts. A
    finishing must leave B's guard standing -- a third press is refused --
    and only B finishing clears it. Drives the REAL seam, worker and Discard
    handler over a fake that holds only what they read."""
    released = {"A": asyncio.Event(), "B": asyncio.Event()}
    workers: list = []
    shown: list[tuple[str, str]] = []

    async def save(_media_id, *, content, analysis_content):
        await released[analysis_content].wait()

    area = SimpleNamespace(text="A")
    fake = SimpleNamespace(
        _library_media_saving_analysis=None,
        _library_media_editing_analysis=True,
        _library_media_analysis_draft="A",
        _library_media_detail={"content": "doc"},
        _mounted_library_media_viewer=lambda: SimpleNamespace(
            show_form_status=lambda form, text: shown.append((form, text))
        ),
        _library_media_reader_target_id=lambda: "local:media:1",
        query_one=lambda _selector, _type=None: area,
        _sanitize_media_field=lambda value, max_length: value,
        _register_footer_shortcuts=lambda: None,
        run_worker=workers.append,
        _save_library_media_analysis=save,
        _sync_library_media_viewer_or_recompose=lambda: None,
        # TASK-34000.32 (L-07): Cancel names its focus target (the opener).
        _library_media_form_opener=lambda _kind: "#library-media-analysis-edit",
        _sync_library_media_viewer_focusing=lambda _selector: None,
    )
    fake._run_library_media_analysis_form_save = MethodType(
        LibraryMediaController._run_library_media_analysis_form_save, fake
    )

    def press() -> None:
        LibraryMediaController._save_library_media_analysis_from_form(fake)

    press()
    LibraryMediaController.handle_library_media_analysis_cancel(
        fake, SimpleNamespace(stop=lambda: None)
    )
    assert not fake._library_media_saving_analysis
    area.text = "B"
    press()
    assert len(workers) == 2 and fake._library_media_saving_analysis
    save_a, save_b = (asyncio.create_task(work) for work in workers)
    await asyncio.sleep(0)

    released["A"].set()
    await save_a
    assert fake._library_media_saving_analysis, "A cleared B's guard"
    press()
    assert len(workers) == 2, "a third save started while B was in flight"
    assert shown == [("analysis", "Already saving.")], shown

    released["B"].set()
    await save_b
    assert not fake._library_media_saving_analysis


class _Sink:
    """Stands in for every receiver seam a reset's method reaches but the
    pin does not read: any attribute, call or ``await`` yields another sink."""

    def __getattr__(self, _name):
        return _Sink()

    def __call__(self, *_args, **_kwargs):
        return _Sink()

    def __await__(self):
        async def _done():
            return _Sink()

        return _done().__await__()

    def __bool__(self) -> bool:
        return False


class _SinkReceiver(_Sink):
    """A sink that holds a real media state plus the few seams a method must
    see to reach its N-6 reset; every other attribute is a sink."""

    def __init__(self, state: LibraryMediaState, **seams) -> None:
        self._media_state = state
        self._library_navigation_context_generation = 0
        self.__dict__.update(seams)


def _stranded_form_state() -> LibraryMediaState:
    state = LibraryMediaState()
    state.editing_analysis = True
    state.saving_analysis = object()
    return state


def _assert_guard_cleared(state: LibraryMediaState) -> None:
    assert state.saving_analysis is None
    assert not state.editing_analysis


def test_exiting_the_media_viewer_never_strands_the_analysis_save_guard():
    """Review rb8 m-2 (N-6, H11): ``‹ Back`` / Escape from the plain viewer."""
    state = _stranded_form_state()
    fake = _SinkReceiver(
        state, _library_media_editor_dirty=lambda: False, call_next=lambda *_a: None
    )
    LibraryMediaController._exit_library_media_viewer(fake)
    _assert_guard_cleared(state)


def test_the_viewer_back_key_never_strands_the_analysis_save_guard():
    """Review rb8 m-2 (N-6, H12): Escape from the analysis form steps back."""
    state = _stranded_form_state()
    fake = _SinkReceiver(
        state,
        _library_media_editor_dirty=lambda: False,
        _sync_library_media_viewer_or_recompose=lambda: None,
    )
    LibraryMediaController.action_library_media_viewer_back(fake)
    _assert_guard_cleared(state)


async def test_deleting_the_open_media_item_never_strands_the_analysis_save_guard():
    """Review rb8 m-2 (N-6, H13): a successful trash of the open item."""
    state = _stranded_form_state()

    async def run_service_call(fn, **kwargs):
        return None

    fake = _SinkReceiver(
        state,
        app_instance=SimpleNamespace(
            media_reading_scope_service=SimpleNamespace(delete_media_item=lambda **_kw: None)
        ),
        _required_library_media_backing_id=lambda _media_id: 7,
        _run_library_service_call=run_service_call,
        _library_media_browse_controller=SimpleNamespace(retained_items=()),
        _local_source_records={"media": ()},
        _local_source_counts={"media": 1},
        _source_record_id=lambda record: "",
        is_mounted=False,
    )
    await LibraryMediaController._delete_library_media_item(fake, "local:media:7")
    _assert_guard_cleared(state)


async def test_a_rail_press_never_strands_the_analysis_save_guard():
    """Review rb8 m-2 (N-6, screen body): a rail-row press while source
    admission is held resets the analysis form, and so its guard."""

    class _Flushed:
        kind = NoteFlushOutcomeKind.PERMITTED

    async def flush_note():
        return _Flushed()

    async def permitted():
        return True

    state = _stranded_form_state()
    fake = _SinkReceiver(
        state,
        _prompts_state=SimpleNamespace(mutation_in_flight=False, dirty=False),
        _notes_state=SimpleNamespace(
            source="", view="list", load_state="", selected_note_id=""
        ),
        _library_selected_row_id="",
        _pending_library_source_open=None,
        _library_note_session=SimpleNamespace(snapshot=None),
        _flush_library_note_save=flush_note,
        _flush_library_prompt_save=permitted,
        _flush_library_skill_save=permitted,
        _library_media_editor_dirty=lambda: False,
        _try_switch_retained_library_notes_route=lambda _row_id: False,
        _rail_switch_keeps_media_reader=lambda: False,
        query_one=lambda *_a, **_kw: SimpleNamespace(region=SimpleNamespace(width=0)),
        focused=None,
    )
    try:
        await LibraryScreen._select_library_rail_row_after_source_admission(
            fake, LIBRARY_ROW_BROWSE_SKILLS
        )
    except Exception:
        pass  # the reset runs well before the tail the fake does not model
    _assert_guard_cleared(state)


async def test_opening_a_media_item_by_id_never_strands_the_analysis_save_guard():
    """Review rb8 m-2 (N-6, screen body): the by-id open (Search/RAG Open)."""

    class _Flushed:
        kind = NoteFlushOutcomeKind.PERMITTED

    async def flush_note():
        return _Flushed()

    state = _stranded_form_state()
    fake = _SinkReceiver(
        state,
        _prompts_state=SimpleNamespace(mutation_in_flight=False),
        _flush_library_note_save=flush_note,
        _library_media_editor_dirty=lambda: False,
        _library_media_reader_identity=lambda _record_id: None,
    )
    try:
        await LibraryScreen._open_library_item_by_id(fake, "media", "local:media:7")
    except Exception:
        pass  # the reset runs well before the tail the fake does not model
    _assert_guard_cleared(state)
