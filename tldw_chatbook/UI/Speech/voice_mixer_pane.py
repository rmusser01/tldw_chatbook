"""The Kokoro Voice Mixer view (spec §5): build, preview, save and use mixes.

Replaces the old Voice Blends pane and dialog. The draft logic lives in
``voice_mixer_model``; this module is the Textual surface around it.

Preview has its own synthesis path on purpose: ``STTSPlaygroundGenerateEvent``
results are delivered only to a mounted playground, so a preview sent that
way would be dropped while the mixer is open. It synthesizes through the
shared TTS service and plays on a pane-owned ``FileOutputSurface``, the
first-run wizard's sample pattern.
"""

from __future__ import annotations

import asyncio
import random
import sys
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.events import Event, Mount
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, Input, Select, Static

from tldw_chatbook.config import get_cli_setting
from tldw_chatbook.TTS import get_tts_service
from tldw_chatbook.TTS.kokoro_voice_mix import (
    KOKORO_MIX_VOICES,
    MAX_MIX_VOICES,
    STARTER_MIXES,
    KokoroMixError,
    MixTerm,
    StarterMix,
    parse_recipe,
    starter_by_id,
    validate_mix,
)
from tldw_chatbook.TTS.kokoro_voice_mix_store import (
    KokoroMixStoreError,
    MixStore,
    SavedMix,
    kokoro_mix_choices,
    load_mix_store,
    new_mix_id,
    save_mix_store,
    soft_delete_mix,
    unique_mix_name,
    upsert_mix,
)
from tldw_chatbook.TTS.legacy_catalogs import KOKORO_VOICE_OPTIONS, LEGACY_DEFAULT_MODELS
from tldw_chatbook.UI.file_output_attempt import FileOutputSurface
from tldw_chatbook.UI.Lab_Modules.lab_speech_status import (
    speech_local_dependency_availability,
)
from tldw_chatbook.UI.Wizards.first_run_voice_step_state import synthesize_wav_sample
from tldw_chatbook.Utils.input_validation import escape_markup
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Utils.prune_safe_select import PruneSafeSelect

from . import voice_mixer_model as model

DISCARD_CONFIRMATION = "The mixer has changes that are not saved. They will be lost."
DELETE_CONFIRMATION = (
    "Screens already using this mix keep using it, but it leaves the voice lists. "
    "Some screens may switch to another voice the next time they open."
)
KOKORO_NOT_INSTALLED = "Local Kokoro isn't installed (tldw_chatbook[local_tts])"
KOKORO_PYTORCH_UNSUPPORTED = "Kokoro PyTorch doesn't run on Python 3.13+; select ONNX instead"
# local_tts installs `kokoro`, the PyTorch runtime, only below Python 3.13 (pyproject.toml).
_LOCAL_TTS_INSTALLS_KOKORO_PYTORCH = sys.version_info < (3, 13)
SERVICE_UNAVAILABLE = "The TTS service is unavailable"
_BAR_CELLS = 10


class KokoroMixUseRequested(Message):
    """Ask the Speech view to select this Kokoro mix in the playground."""

    def __init__(self, voice_id: str) -> None:
        super().__init__()
        self.voice_id = voice_id


def _bar(weight: float) -> str:
    filled = min(_BAR_CELLS, max(1, round(weight * _BAR_CELLS)))
    return "█" * filled + "░" * (_BAR_CELLS - filled)


def _index(widget: Any) -> int:
    return int(widget.id.rsplit("-", 1)[1])


class WeightBar(Static, can_focus=True):
    """A row's weight; ``left``/``right`` step it while focused."""

    BINDINGS = [
        Binding("left", "step(-1)", "Lower weight", show=False),
        Binding("right", "step(1)", "Raise weight", show=False),
    ]

    class Stepped(Message):
        def __init__(self, bar: WeightBar, steps: int) -> None:
            super().__init__()
            self.bar = bar
            self.steps = steps

    def __init__(self, weight: float, **kwargs: Any) -> None:
        super().__init__(_bar(weight), markup=False, **kwargs)

    def action_step(self, steps: int) -> None:
        self.post_message(self.Stepped(self, steps))


def _button(label: str, button_id: str, tooltip: str, classes: str = "voice-mixer-action") -> Button:
    button = Button(label, id=button_id, classes=classes, compact=True)
    button.tooltip = tooltip
    return button


def _label(text: str) -> Static:
    return Static(text, classes="speech-setting-label", markup=False)


class VoiceMixerPane(Vertical):
    """Mix up to five Kokoro voices, preview the mix, and save or use it."""

    def __init__(self, **kwargs: Any) -> None:
        classes = kwargs.pop("classes", "")
        super().__init__(classes=f"speech-pane voice-mixer-pane {classes}".strip(), **kwargs)
        self.draft = model.MixerDraft()
        self._baseline = model.MixerDraft()
        self._store = MixStore()
        self._rng = random.Random()
        self._preview_model_id = LEGACY_DEFAULT_MODELS["kokoro"]
        self._preview_output = FileOutputSurface()
        self._preview_running = False

    # -- layout ---------------------------------------------------------------

    def compose(self) -> ComposeResult:
        starters = kokoro_mix_choices(MixStore())
        yield Static("Voice Mixer · Kokoro", classes="speech-pane-title")
        yield Horizontal(
            _label("Name"),
            Input(placeholder="Name this mix", id="voice-mixer-name", classes="speech-setting-control"),
            classes="speech-setting-row",
        )
        yield Static("", id="voice-mixer-name-error", classes="voice-mixer-error", markup=False)
        yield Horizontal(
            Static("", classes="voice-mixer-base-col"),
            Static("Voice", classes="voice-mixer-voice", markup=False),
            Static("Weight", classes="voice-mixer-weight-head", markup=False),
            Static("Share", classes="voice-mixer-share", markup=False),
            classes="voice-mixer-header",
        )
        yield Vertical(id="voice-mixer-rows")
        yield Horizontal(
            _button("+ Add voice", "voice-mixer-add", "Add a stock Kokoro voice (up to five)"),
            _button("Surprise me", "voice-mixer-surprise", "A random mix in the base voice's language"),
            classes="voice-mixer-actions",
        )
        yield Horizontal(
            _label("Speed"),
            _button("−", "voice-mixer-speed-minus", "Slower", "voice-mixer-cell"),
            Static(f"{self.draft.speed:.2f}", id="voice-mixer-speed-value", markup=False),
            _button("+", "voice-mixer-speed-plus", "Faster", "voice-mixer-cell"),
            classes="speech-setting-row",
        )
        yield Horizontal(
            _label("Recipe"),
            Input(placeholder="af_nicole+af_aoede(0.2)", id="voice-mixer-recipe", classes="speech-setting-control"),
            classes="speech-setting-row",
        )
        yield Static("", id="voice-mixer-recipe-error", classes="voice-mixer-error", markup=False)
        yield Horizontal(
            _label("Sample"),
            Input(STARTER_MIXES[0].sample_text, id="voice-mixer-sample", classes="speech-setting-control"),
            classes="speech-setting-row",
        )
        preview = _button("▶ Preview", "voice-mixer-preview", "Checking Kokoro…")
        preview.disabled = True
        yield Horizontal(
            preview,
            _button("Save", "voice-mixer-save", "Save this mix"),
            _button("Save as new", "voice-mixer-save-new", "Save a copy as a new mix"),
            classes="voice-mixer-actions",
        )
        yield Static("", id="voice-mixer-preview-status", classes="voice-mixer-status", markup=False)
        yield Static("", id="voice-mixer-status", classes="voice-mixer-status", markup=False)
        yield Horizontal(
            _label("Starter mixes"),
            PruneSafeSelect(
                starters,
                value=starters[0][1],
                allow_blank=False,
                id="voice-mixer-starter-select",
                classes="speech-setting-control",
            ),
            _button("Use", "voice-mixer-starter-use", "Speak with this starter in the playground"),
            _button("Duplicate", "voice-mixer-starter-duplicate", "Save an editable copy"),
            classes="speech-setting-row voice-mixer-library",
        )
        yield Horizontal(
            _label("My mixes"),
            PruneSafeSelect(
                [],
                prompt="No saved mixes",
                id="voice-mixer-mine-select",
                classes="speech-setting-control",
            ),
            _button("Use", "voice-mixer-mine-use", "Speak with this mix in the playground"),
            _button("Edit", "voice-mixer-mine-edit", "Load this mix into the mixer"),
            _button("Delete", "voice-mixer-mine-delete", "Remove this mix from the voice lists"),
            classes="speech-setting-row voice-mixer-library",
        )

    async def on_event(self, event: Event) -> None:
        """Drop the Mount of a pane going away before it composed (TASK-48547).

        Textual mounts no children into a pruning widget, or into any widget
        once the app is exiting, but still sends it Mount, and ``on_mount``
        queries those children.
        """
        if isinstance(event, Mount) and (
            self._pruning or self._closing or self.app._exit
        ):
            return
        await super().on_event(event)

    async def on_mount(self) -> None:
        self._reload_store()
        # The engine's own switch picks the runtime Preview needs. With ONNX on, the
        # engine falls back to PyTorch when kokoro_onnx is missing; never the reverse.
        use_onnx = bool(get_cli_setting("app_tts", "KOKORO_USE_ONNX", True))
        installed = speech_local_dependency_availability(refresh=True, kokoro_use_onnx=use_onnx).kokoro or (
            use_onnx and speech_local_dependency_availability(refresh=True, kokoro_use_onnx=False).kokoro
        )
        if installed:
            self.run_worker(
                self._check_readiness(),
                group="voice-mixer-readiness",
                exclusive=True,
                exit_on_error=False,
            )
        elif use_onnx or _LOCAL_TTS_INSTALLS_KOKORO_PYTORCH:
            self._block_preview(KOKORO_NOT_INSTALLED)
        else:
            self._block_preview(KOKORO_PYTORCH_UNSUPPORTED)
        await self._render_draft()

    def on_unmount(self) -> None:
        self._preview_output.stop()

    def has_unsaved_editor_state(self) -> bool:
        """Whether the draft differs from the mix it was loaded from (or the empty draft)."""
        d, b = self.draft, self._baseline
        return (d.terms, d.speed, d.name) != (b.terms, b.speed, b.name)

    # -- rendering ------------------------------------------------------------

    def _row(self, i: int, term: MixTerm, share: int) -> Horizontal:
        base = _button(
            "★" if i == 0 else "☆",
            f"voice-mixer-base-{i}",
            "Base voice (sets the language)" if i == 0 else "Make this the base voice",
            "voice-mixer-cell voice-mixer-base",
        )
        return Horizontal(
            base,
            PruneSafeSelect(
                KOKORO_VOICE_OPTIONS,
                value=term.voice_id,
                allow_blank=False,
                id=f"voice-mixer-voice-{i}",
                classes="voice-mixer-voice speech-setting-control",
            ),
            _button("−", f"voice-mixer-minus-{i}", "Lower weight", "voice-mixer-cell voice-mixer-minus"),
            WeightBar(term.weight, id=f"voice-mixer-weight-{i}", classes="voice-mixer-weight"),
            _button("+", f"voice-mixer-plus-{i}", "Raise weight", "voice-mixer-cell voice-mixer-plus"),
            Static(f"{share}%", id=f"voice-mixer-share-{i}", classes="voice-mixer-share", markup=False),
            _button("✕", f"voice-mixer-remove-{i}", "Remove this voice", "voice-mixer-cell voice-mixer-remove"),
            classes="voice-mixer-row",
        )

    async def _render_draft(self, *, sync_recipe: bool = True, sync_name: bool = False) -> None:
        """Show ``self.draft``. Rows are rebuilt (the one await) last.

        Nothing here or in a caller queries the DOM after an await: the pane
        can be removed meanwhile, and a ``NoMatches`` in a handler ends the app.
        """
        terms = self.draft.terms
        percents = model.shares(terms)
        self.query_one("#voice-mixer-add", Button).disabled = len(terms) >= MAX_MIX_VOICES
        self.query_one("#voice-mixer-speed-value", Static).update(f"{self.draft.speed:.2f}")
        if sync_recipe:
            recipe = self.query_one("#voice-mixer-recipe", Input)
            with recipe.prevent(Input.Changed):
                recipe.value = self.draft.recipe
            self._recipe_error("")
        if sync_name:
            name = self.query_one("#voice-mixer-name", Input)
            with name.prevent(Input.Changed):
                name.value = self.draft.name
            self._name_error("")
        rows = self.query_one("#voice-mixer-rows", Vertical)
        if len(rows.query(".voice-mixer-row")) == len(terms) and terms:
            for i, term in enumerate(terms):
                select = self.query_one(f"#voice-mixer-voice-{i}", Select)
                with select.prevent(Select.Changed):
                    select.value = term.voice_id
                self.query_one(f"#voice-mixer-weight-{i}", WeightBar).update(_bar(term.weight))
                self.query_one(f"#voice-mixer-share-{i}", Static).update(f"{percents[i]}%")
                base = self.query_one(f"#voice-mixer-base-{i}", Button)
                base.label = "★" if i == 0 else "☆"
                base.tooltip = "Base voice (sets the language)" if i == 0 else "Make this the base voice"
        else:
            await rows.remove_children()
            if terms:
                await rows.mount_all(self._row(i, t, percents[i]) for i, t in enumerate(terms))
            else:
                hint = Static(
                    "Add a voice, paste a recipe, or duplicate a starter below.",
                    classes="voice-mixer-hint",
                    markup=False,
                )
                await rows.mount_all([hint])  # Unlike mount(), quiet as the app exits.

    async def _apply(self, draft: model.MixerDraft, **kwargs: bool) -> None:
        self.draft = draft
        await self._render_draft(**kwargs)

    async def _load(self, draft: model.MixerDraft) -> None:
        """Make ``draft`` the editor's content and its unsaved-edits baseline."""
        self._baseline = draft
        await self._apply(draft, sync_name=True)

    def _live_row(self, widget: Widget) -> int | None:
        """``widget``'s row index, or None for an event queued from a row a
        rebuild has since removed (its index may now name another voice)."""
        index = _index(widget)
        return index if widget.is_attached and index < len(self.draft.terms) else None

    def _line(self, line_id: str, text: str) -> None:
        line = self.query_one(f"#{line_id}", Static)
        line.update(text)
        line.display = bool(text)

    def _recipe_error(self, text: str) -> None:
        self._line("voice-mixer-recipe-error", text)

    def _name_error(self, text: str) -> None:
        self._line("voice-mixer-name-error", text)

    def _status(self, text: str) -> None:
        self._line("voice-mixer-status", text)

    def _preview_status(self, text: str) -> None:
        self._line("voice-mixer-preview-status", text)

    # -- store ----------------------------------------------------------------

    def _reload_store(self) -> None:
        self._store = load_mix_store()
        if self._store.error:
            self._status(
                f"Kokoro voice mixes file can't be read: {self._store.error}. "
                "Fix or move the file to save mixes."
            )
        mine = kokoro_mix_choices(self._store)[len(STARTER_MIXES):]
        select = self.query_one("#voice-mixer-mine-select", Select)
        previous = select.value
        select.set_options(mine)
        select.prompt = "Choose a saved mix" if mine else "No saved mixes"
        if any(value == previous for _, value in mine):
            select.value = previous
        self._sync_mine_buttons()

    def _sync_mine_buttons(self) -> None:
        empty = self._selected_mine() is None
        for name in ("use", "edit", "delete"):
            self.query_one(f"#voice-mixer-mine-{name}", Button).disabled = empty

    def _selected_mine(self) -> SavedMix | None:
        value = self.query_one("#voice-mixer-mine-select", Select).value
        return self._store.by_voice_id(value) if isinstance(value, str) else None

    def _write(self, store: MixStore) -> bool:
        """Save the store; on failure show why and keep the draft."""
        try:
            save_mix_store(store)
        except (KokoroMixStoreError, OSError) as exc:
            message = f"Could not save Kokoro voice mixes: {exc}"
            self._status(message)
            self.app.notify(message, severity="error", markup=False)
            return False
        self._reload_store()
        return True

    async def _save(self, *, as_new: bool) -> None:
        draft = self.draft
        try:
            validate_mix(draft.terms, draft.speed)
        except KokoroMixError as exc:
            self._recipe_error(str(exc))
            return
        store = load_mix_store()
        # Only an active mix is updated in place. One another app instance has
        # deleted meanwhile is saved as a new mix, so the work is kept and listed.
        existing = None if as_new else next((m for m in store.active() if m.id == draft.mix_id), None)
        if existing is not None:
            mix = replace(existing, name=draft.name, terms=draft.terms, speed=draft.speed)
        else:
            mix = SavedMix(new_mix_id(), draft.name, draft.terms, draft.speed)
        try:
            store = upsert_mix(store, mix)
        except KokoroMixError as exc:  # terms were valid, so it is the name
            self._name_error(str(exc))
            return
        if not self._write(store):
            return
        saved = next(m for m in store.mixes if m.id == mix.id)
        self._saved(saved)
        await self._load(replace(draft, name=saved.name, mix_id=saved.id))

    def _saved(self, mix: SavedMix) -> None:
        self.query_one("#voice-mixer-mine-select", Select).value = mix.voice_id
        self._sync_mine_buttons()
        self._status(f"Saved mix '{mix.name}'.")
        self.app.notify(f"Saved mix '{mix.name}'", markup=False)

    # -- draft edits ----------------------------------------------------------

    @on(Input.Changed, "#voice-mixer-name")
    def _name_changed(self, event: Input.Changed) -> None:
        event.stop()
        self.draft = replace(self.draft, name=event.value)
        self._name_error("")

    @on(Input.Changed, "#voice-mixer-recipe")
    async def _recipe_changed(self, event: Input.Changed) -> None:
        event.stop()
        text = event.value.strip()
        if text == self.draft.recipe:
            self._recipe_error("")
            return
        try:
            parsed = model.draft_from_recipe(text)
        except KokoroMixError as exc:
            self._recipe_error(str(exc))
            return
        self._recipe_error("")
        await self._apply(replace(self.draft, terms=parsed.terms), sync_recipe=False)

    @on(Select.Changed, ".voice-mixer-voice")
    async def _voice_changed(self, event: Select.Changed) -> None:
        event.stop()
        i, voice = self._live_row(event.select), event.value
        terms = list(self.draft.terms)
        # A new row's Changed from mount can arrive after a faster edit set the
        # select in place; a select that no longer holds the value makes it stale.
        stale = voice != event.select.value
        if i is None or stale or voice == terms[i].voice_id or not isinstance(voice, str):
            return
        if any(t.voice_id == voice for t in terms):
            with event.select.prevent(Select.Changed):
                event.select.value = terms[i].voice_id
            self._recipe_error(f"Duplicate voice '{voice}' in voice mix")
            return
        terms[i] = MixTerm(voice, terms[i].weight)
        await self._apply(replace(self.draft, terms=tuple(terms)))

    @on(Button.Pressed, ".voice-mixer-minus")
    async def _minus(self, event: Button.Pressed) -> None:
        await self._row_edit(event, event.button, lambda i: model.step_weight(self.draft, i, -1))

    @on(Button.Pressed, ".voice-mixer-plus")
    async def _plus(self, event: Button.Pressed) -> None:
        await self._row_edit(event, event.button, lambda i: model.step_weight(self.draft, i, 1))

    @on(WeightBar.Stepped)
    async def _bar_stepped(self, event: WeightBar.Stepped) -> None:
        await self._row_edit(event, event.bar, lambda i: model.step_weight(self.draft, i, event.steps))

    @on(Button.Pressed, ".voice-mixer-base")
    async def _base(self, event: Button.Pressed) -> None:
        await self._row_edit(event, event.button, lambda i: model.make_base(self.draft, i))

    @on(Button.Pressed, ".voice-mixer-remove")
    async def _remove(self, event: Button.Pressed) -> None:
        await self._row_edit(event, event.button, lambda i: model.remove_voice(self.draft, i))

    async def _row_edit(
        self, event: Message, widget: Widget, edit: Callable[[int], model.MixerDraft]
    ) -> None:
        event.stop()
        index = self._live_row(widget)
        if index is not None:
            await self._apply(edit(index))

    @on(Button.Pressed, "#voice-mixer-add")
    async def _add(self, event: Button.Pressed) -> None:
        event.stop()
        used = {t.voice_id for t in self.draft.terms}
        group = model.language_group(self.draft.terms[0].voice_id) if self.draft.terms else "en"
        unused = [v for v in KOKORO_MIX_VOICES if v not in used]
        same = [v for v in unused if model.language_group(v) == group]
        try:
            await self._apply(model.add_voice(self.draft, (same or unused)[0]))
        except KokoroMixError as exc:
            self._recipe_error(str(exc))

    @on(Button.Pressed, "#voice-mixer-surprise")
    async def _surprise(self, event: Button.Pressed) -> None:
        event.stop()
        base = self.draft.terms[0].voice_id if self.draft.terms else None
        await self._apply(replace(self.draft, terms=model.surprise(self._rng, base).terms))

    @on(Button.Pressed, "#voice-mixer-speed-minus")
    async def _slower(self, event: Button.Pressed) -> None:
        event.stop()
        await self._apply(model.step_speed(self.draft, -1))

    @on(Button.Pressed, "#voice-mixer-speed-plus")
    async def _faster(self, event: Button.Pressed) -> None:
        event.stop()
        await self._apply(model.step_speed(self.draft, 1))

    # -- save, starters, my mixes ---------------------------------------------

    @on(Button.Pressed, "#voice-mixer-save")
    async def _save_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self._save(as_new=False)

    @on(Button.Pressed, "#voice-mixer-save-new")
    async def _save_new_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self._save(as_new=True)

    @on(Select.Changed, "#voice-mixer-starter-select")
    def _starter_changed(self, event: Select.Changed) -> None:
        event.stop()
        starter = starter_by_id(str(event.value))
        if starter is not None:
            self.query_one("#voice-mixer-sample", Input).value = starter.sample_text

    @on(Button.Pressed, "#voice-mixer-starter-use")
    def _starter_use(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(KokoroMixUseRequested(str(self.query_one("#voice-mixer-starter-select", Select).value)))

    @on(Button.Pressed, "#voice-mixer-starter-duplicate")
    async def _starter_duplicate(self, event: Button.Pressed) -> None:
        event.stop()
        starter = starter_by_id(str(self.query_one("#voice-mixer-starter-select", Select).value))
        if starter is not None:
            await self._replace_draft(lambda: self._duplicate(starter))

    async def _duplicate(self, starter: StarterMix) -> None:
        store = load_mix_store()
        mix = SavedMix(
            new_mix_id(),
            unique_mix_name(store, f"{starter.name} copy"),
            tuple(parse_recipe(starter.recipe)),
            starter.speed,
        )
        store = upsert_mix(store, mix)
        if not self._write(store):
            return
        self._saved(mix)
        await self._load(model.draft_from_recipe(mix.recipe, speed=mix.speed, name=mix.name, mix_id=mix.id))

    @on(Select.Changed, "#voice-mixer-mine-select")
    def _mine_changed(self, event: Select.Changed) -> None:
        event.stop()
        self._sync_mine_buttons()

    @on(Button.Pressed, "#voice-mixer-mine-use")
    def _mine_use(self, event: Button.Pressed) -> None:
        event.stop()
        mix = self._selected_mine()
        if mix is not None:
            self.post_message(KokoroMixUseRequested(mix.voice_id))

    @on(Button.Pressed, "#voice-mixer-mine-edit")
    async def _mine_edit(self, event: Button.Pressed) -> None:
        event.stop()
        if self._selected_mine() is not None:
            await self._replace_draft(self._edit)

    async def _edit(self) -> None:
        """Load the selected mix as the file has it now, after any discard prompt."""
        self._reload_store()
        mix = self._selected_mine()
        if mix is None:  # deleted meanwhile: the list no longer offers it
            return
        try:
            draft = model.draft_from_recipe(mix.recipe, speed=mix.speed, name=mix.name, mix_id=mix.id)
        except KokoroMixError as exc:
            self._status(str(exc))
            return
        self._status("")
        await self._load(draft)

    async def _replace_draft(self, load: Callable[[], Awaitable[None]]) -> None:
        """Run ``load`` now, or once the user agrees to drop unsaved changes.

        Leaving the view still drops them without asking (spec).
        """
        if not self.has_unsaved_editor_state():
            await load()
            return

        async def answered(discard: bool | None) -> None:
            if discard and self.is_attached:
                await load()

        self.app.push_screen(
            ConfirmationDialog(
                title="Discard unsaved changes?",
                message=DISCARD_CONFIRMATION,
                confirm_label="Discard",
                classes="destructive-confirm",
            ),
            answered,
        )

    @on(Button.Pressed, "#voice-mixer-mine-delete")
    def _mine_delete(self, event: Button.Pressed) -> None:
        event.stop()
        mix = self._selected_mine()
        if mix is None:
            return
        self.app.push_screen(
            ConfirmationDialog(
                title=f"Delete mix '{mix.name}'?",
                message=DELETE_CONFIRMATION,
                confirm_label="Delete",
                classes="destructive-confirm",
            ),
            lambda confirmed: self._delete_confirmed(confirmed, mix),
        )

    async def _delete_confirmed(self, confirmed: bool | None, mix: SavedMix) -> None:
        if not confirmed or not self.is_attached:
            return
        if not self._write(soft_delete_mix(load_mix_store(), mix.id)):
            return
        self._status(f"Deleted mix '{mix.name}'.")
        self.app.notify(f"Deleted mix '{mix.name}'", markup=False)
        if self.draft.mix_id == mix.id:  # nothing left to edit: start a fresh draft
            await self._load(model.MixerDraft())

    # -- preview --------------------------------------------------------------

    def _block_preview(self, reason: str) -> None:
        button = self.query_one("#voice-mixer-preview", Button)
        button.disabled = True
        button.tooltip = escape_markup(reason)
        self._preview_status(reason)

    async def _check_readiness(self) -> None:
        try:
            catalog = await (await get_tts_service()).get_catalog("kokoro")
        except Exception:
            catalog = None
        try:
            if catalog is None:
                self._block_preview(SERVICE_UNAVAILABLE)
            elif catalog.health.state != "available":
                self._block_preview(catalog.health.diagnostic or "Kokoro is not ready")
            else:
                if catalog.models:
                    self._preview_model_id = catalog.models[0].model_id
                button = self.query_one("#voice-mixer-preview", Button)
                button.disabled = False
                button.tooltip = "Speak the sample line with this mix"
                self._preview_status("")
        except NoMatches:  # the mixer closed while the catalog loaded
            return

    @on(Button.Pressed, "#voice-mixer-preview")
    def _preview(self, event: Button.Pressed) -> None:
        event.stop()
        if self._preview_running:
            self._preview_status("A preview is already being generated.")
            return
        draft = self.draft
        try:
            validate_mix(draft.terms, draft.speed)
        except KokoroMixError as exc:
            self._recipe_error(str(exc))
            return
        self._preview_running = True
        self._preview_status("Generating preview…")
        attempt = self._preview_output.begin(self.app, self.app.audio_output.begin_intent())
        self.run_worker(
            self._run_preview(draft, self.query_one("#voice-mixer-sample", Input).value, attempt),
            group="voice-mixer-preview",
            exclusive=True,
            exit_on_error=False,
        )

    async def _run_preview(self, draft: model.MixerDraft, text: str, attempt: Any) -> None:
        try:
            try:
                result = await synthesize_wav_sample(
                    provider_id="kokoro",
                    model_id=self._preview_model_id,
                    voice=draft.recipe,
                    text=text,
                    speed=draft.speed,
                    provider_label="Kokoro",
                    service=await get_tts_service(),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                message = f"Preview failed: {exc}"
            else:
                try:
                    played = await self._play(result.body, attempt)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    played = False
                message = "Playing preview." if played else "The preview could not be played."
            try:
                self._preview_status(message)
            except NoMatches:  # the mixer closed while the preview ran
                pass
        finally:
            self._preview_running = False

    async def _play(self, body: bytes, attempt: Any) -> bool:
        """Play ``body`` from a temp WAV (the first-run wizard's sample pattern)."""

        def current() -> bool:
            return self.is_attached and (
                self.app.screen is self.screen or self._preview_output.confirming()
            )

        if not current() or not attempt.ticket.is_current():
            return False

        def write() -> Path:
            path = None
            try:
                with tempfile.NamedTemporaryFile(
                    prefix="chatbook-voice-mix-", suffix=".wav", delete=False
                ) as handle:
                    path = Path(handle.name)
                    handle.write(body)
                return path
            except OSError:
                if path is not None:
                    path.unlink(missing_ok=True)
                raise

        writing = asyncio.create_task(asyncio.to_thread(write))
        try:
            path = await asyncio.shield(writing)
        except asyncio.CancelledError:

            def discard(task: asyncio.Task[Path]) -> None:
                if not task.cancelled() and task.exception() is None:
                    task.result().unlink(missing_ok=True)

            writing.add_done_callback(discard)
            raise
        if (
            not current()
            or self._preview_output.latest is not attempt
            or not attempt.ticket.is_current()
        ):
            path.unlink(missing_ok=True)
            return False
        return await self._preview_output.play(
            attempt,
            path,
            "Voice Mixer preview",
            current,
            release=lambda: path.unlink(missing_ok=True),
        )
