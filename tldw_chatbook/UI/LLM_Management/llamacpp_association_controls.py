"""Explicit saved setups for the current llama.cpp managed model."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from threading import Lock
from typing import TYPE_CHECKING

from textual import on
from textual.containers import Horizontal
from textual.css.query import QueryError
from textual.widgets import Button, Checkbox, Collapsible, Select, Static

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Event_Handlers.LLM_Management_Events.gguf_source_modes import (
    ManagedGGUFChoice,
    managed_gguf_choices,
)
from tldw_chatbook.LLM_Management.llamacpp_associations import (
    LlamaCppAssociation,
    LlamaCppAssociationConflict,
    LlamaCppAssociationDamaged,
    LlamaCppAssociationDocumentV1,
    LlamaCppAssociationError,
    LlamaCppAssociationRepository,
    LlamaCppAssociationResolution,
    resolve_association,
)
from tldw_chatbook.LLM_Management.llamacpp_profiles import (
    LlamaCppProfileDocumentV1,
    LlamaCppProfileError,
)
from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
    RuntimeCatalog,
    RuntimeRegistryError,
)
from tldw_chatbook.Model_Artifacts import (
    ArtifactError,
    ArtifactRef,
    ModelArtifactService,
)
from tldw_chatbook.Utils.prune_safe_select import PruneSafeSelect
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

if TYPE_CHECKING:
    from textual.screen import Screen

    from .llamacpp_runtime_controls import LlamaCppRuntimeControls
    from .llamacpp_setup_view import LlamaCppSetupView

_CHANGED = "The saved setup or launch draft changed. Reload and try again."


class _Publication:
    """Fence the final atomic replace against a departure or draft change."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._cancelled = False

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True

    @contextmanager
    def publish(self) -> Iterator[None]:
        with self._lock:
            if self._cancelled:
                raise LlamaCppAssociationConflict(_CHANGED)
            yield


@dataclass(frozen=True)
class _Owners:
    profiles: LlamaCppProfileDocumentV1
    runtimes: RuntimeCatalog
    models: frozenset[ArtifactRef]

    def resolve(self, row: LlamaCppAssociation) -> LlamaCppAssociationResolution:
        return resolve_association(
            row,
            managed_models=self.models,
            profiles=self.profiles,
            runtimes=self.runtimes,
        )


class LlamaCppAssociationControls(Collapsible):
    """Resolve a saved setup before applying it to the next launch."""

    def __init__(
        self,
        setup: LlamaCppSetupView,
        runtime: LlamaCppRuntimeControls,
        repository: LlamaCppAssociationRepository,
        *,
        selected_model: Callable[[], ArtifactRef | None],
        model_choices: Callable[[], tuple[ManagedGGUFChoice, ...]],
        artifact_service: Callable[[], ModelArtifactService],
    ) -> None:
        self._entries = PruneSafeSelect(
            [],
            prompt="Saved model setup",
            id="llamacpp-association-model",
            disabled=True,
        )
        self._include_runtime = Checkbox(
            "Remember selected runtime",
            id="llamacpp-association-runtime",
            disabled=True,
        )
        self._status = Static(
            "Open to see saved setups.",
            id="llamacpp-association-status",
            classes="llamacpp-status",
            markup=False,
        )
        self._buttons = {
            action: Button(label, id=f"llamacpp-association-{action}", disabled=True)
            for action, label in (
                ("remember", "Remember setup"),
                ("recall", "Recall setup"),
                ("forget", "Forget setup…"),
                ("reload", "Reload setups"),
                ("recover", "Recover previous…"),
            )
        }
        super().__init__(
            self._status,
            self._include_runtime,
            Horizontal(
                self._buttons["remember"],
                self._buttons["recall"],
                classes="button-group",
            ),
            self._entries,
            Horizontal(
                self._buttons["forget"],
                self._buttons["reload"],
                self._buttons["recover"],
                classes="button-group",
            ),
            title="Saved setups",
            collapsed=True,
            id="llamacpp-associations",
        )
        self._setup = setup
        self._runtime = runtime
        self.repository = repository
        self._selected_model = selected_model
        self._model_choices = model_choices
        self._artifact_service = artifact_service
        self._model: ArtifactRef | None = None
        self._document: LlamaCppAssociationDocumentV1 | None = None
        self._reload_on_entry = True
        self._shown_options: tuple[tuple[str, ArtifactRef], ...] = ()
        self._presentation: tuple[object, ...] | None = None
        self._follow_source = True
        self._notice = ""
        self._recoverable = False
        self._action: str | None = None
        self._generation = 0
        self._confirmation: ConfirmationDialog | None = None
        self._confirmation_suspend = False
        self._publication: _Publication | None = None

    @property
    def recalling(self) -> bool:
        """Whether Start must wait for the next-launch choice to settle."""
        return self._action == "recall"

    def on_mount(self) -> None:
        self.app.screen_change_signal.subscribe(self, self._screen_changed)

    def on_unmount(self) -> None:
        self.app.screen_change_signal.unsubscribe(self)
        self.deactivate()

    def _screen_changed(self, screen: Screen) -> None:
        if self.is_attached and screen is self.screen:
            self._confirmation_suspend = False
            self.refresh_owner_state()
        elif (
            self.is_attached
            and self.screen in self.app.screen_stack
            and screen is not self._confirmation
        ):
            self.deactivate()

    def owns_confirmation_suspend(self) -> bool:
        """Recognize this pane's own confirmation while the Lab is suspended."""
        expected = (
            self._confirmation_suspend
            and self._confirmation is not None
            and self.app.screen is self._confirmation
            and all(node.display for node in self.ancestors_with_self)
        )
        self._confirmation_suspend = False
        return expected

    def _visible(self) -> bool:
        return (
            self.is_attached
            and not self.collapsed
            and self.screen is self.app.screen
            and all(node.display for node in self.ancestors_with_self)
        )

    def deactivate(self) -> None:
        """Invalidate pending reads and revoke publication by the old view."""
        self._confirmation = None
        self._confirmation_suspend = False
        self._reload_on_entry = True
        self._invalidate_action()

    def draft_changed(self) -> None:
        """Invalidate an action that captured a different launch draft."""
        if self._action in {"remember", "recall"}:
            self._invalidate_action()

    def _invalidate_action(self) -> None:
        self._generation += 1
        if self._publication is not None:
            self._publication.cancel()

    def refresh_owner_state(self) -> None:
        """Update the exact selection and status from the owner projections."""
        if not self.is_attached or self.collapsed:
            return
        model = self._selected_model()
        if model != self._model:
            self._model = model
            self._follow_source = True
            self._notice = ""
            if self._action in {"remember", "recall", "forget"}:
                self._invalidate_action()
        self._render_setups()
        if self._reload_on_entry and self._action is None and self._visible():
            self._reload_on_entry = False
            self._start("reload")

    @staticmethod
    def _model_token(ref: ArtifactRef) -> str:
        digest = sha256("\0".join(ref.to_dict().values()).encode("ascii")).hexdigest()
        return digest[:12]

    def _render_setups(self) -> None:
        if not self.is_attached:
            return
        profiles = self._setup.profile_catalog
        runtimes = self._runtime.association_catalog
        choices = self._model_choices()
        busy = self._action is not None
        key = (
            self._model,
            self._document,
            profiles,
            runtimes,
            choices,
            self._notice,
            self._recoverable,
            busy,
            self._entries.value,
        )
        if key == self._presentation:
            return
        document = self._document
        current = document.find(self._model) if document else None
        rows = document.associations if document else ()
        labels = {choice.reference: choice.label for choice in choices}
        options: list[tuple[str, ArtifactRef]] = []
        for row in rows:
            ref = row.model_ref
            token = self._model_token(ref)
            label = labels.get(ref)
            if label and label.isprintable() and "/" not in label and "\\" not in label:
                text = f"{label[:72]} · {token}"
            else:
                text = f"{'Model' if ref in labels else 'Missing model'} {token}"
            options.append((text, ref))
        selected = self._entries.value
        with self._entries.prevent(Select.Changed):
            if tuple(options) != self._shown_options:
                self._entries.set_options(options)
                self._shown_options = tuple(options)
            refs = {ref for _, ref in options}
            if self._follow_source:
                self._entries.value = current.model_ref if current else Select.NULL
            elif selected in refs:
                self._entries.value = selected
        self._follow_source = False
        self._presentation = (*key[:-1], self._entries.value)
        listed = document.find(self._entries.value) if document else None
        if current is None:
            summary = (
                "Choose a managed GGUF to remember or recall a setup."
                if self._model is None
                else "No setup remembered for this exact model."
            )
        else:
            summary = self._row_status(current, labels, profiles, runtimes)
        if listed is not None and listed != current:
            summary += "\nSelected saved setup\n"
            summary += self._row_status(listed, labels, profiles, runtimes)
        self._status.update("\n".join(part for part in (self._notice, summary) if part))
        self._entries.disabled = busy or not options
        self._include_runtime.disabled = busy or self._model is None
        self._buttons["remember"].disabled = (
            busy or document is None or self._model is None
        )
        self._buttons["recall"].disabled = busy or current is None
        self._buttons["forget"].disabled = busy or listed is None
        self._buttons["reload"].disabled = busy
        self._buttons["recover"].disabled = busy or not self._recoverable
        self._buttons["recover"].display = self._recoverable

    def _row_status(
        self,
        row: LlamaCppAssociation,
        labels: dict[ArtifactRef, str],
        profiles: LlamaCppProfileDocumentV1,
        runtimes: RuntimeCatalog,
    ) -> str:
        resolution = resolve_association(
            row, managed_models=frozenset(labels), profiles=profiles, runtimes=runtimes
        )
        summary = self._summary(row, profiles, runtimes)
        if resolution.unresolved:
            summary += "\nUnavailable: " + ", ".join(resolution.unresolved) + "."
        return summary

    def _summary(
        self,
        row: LlamaCppAssociation,
        profiles: LlamaCppProfileDocumentV1,
        runtimes: RuntimeCatalog,
    ) -> str:
        if row.profile_id is None:
            profile = "Runtime defaults"
        else:
            profile = next(
                (
                    item.name
                    for item in profiles.profiles
                    if item.profile_id == row.profile_id
                ),
                f"Missing tuning profile {row.profile_id[:8]}",
            )
        runtime = (
            self._runtime.label(row.runtime_ref, runtimes)
            if row.runtime_ref is not None
            else "Keep current runtime"
        )
        return f"Model {self._model_token(row.model_ref)}\n{profile}\n{runtime}"

    @on(Collapsible.Toggled)
    def _toggled(self, event: Collapsible.Toggled) -> None:
        if event.collapsible is self:
            if self.collapsed:
                self.deactivate()
            else:
                self.refresh_owner_state()

    @on(Select.Changed, "#llamacpp-association-model")
    def _entry_changed(self, event: Select.Changed) -> None:
        event.stop()
        if self._action == "forget":
            self._invalidate_action()
        self._render_setups()

    @on(Checkbox.Changed, "#llamacpp-association-runtime")
    def _runtime_choice_changed(self, event: Checkbox.Changed) -> None:
        event.stop()
        if self._action == "remember":
            self.draft_changed()

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        button = event.button
        action = (button.id or "").removeprefix("llamacpp-association-")
        if self._buttons.get(action) is button:
            event.stop()
            self._start(action)

    def _start(self, action: str) -> None:
        if self._action is not None or not self._visible():
            return
        self._action = action
        self._notice = ""
        self._publication = _Publication()
        self.refresh_owner_state()
        draft = self._draft() if action in {"remember", "recall"} else None
        self.run_worker(
            self._run(action, self._publication, self._generation, draft),
            group="llamacpp-associations",
            exclusive=True,
        )

    def _current(
        self, generation: int, draft: tuple[object, ...] | None = None
    ) -> bool:
        if generation != self._generation or not self._visible():
            return False
        if draft is None:
            return True
        try:
            return draft == self._draft()
        except QueryError:
            return False

    def _draft(self) -> tuple[object, ...]:
        return (
            self._selected_model(),
            self._include_runtime.value,
            *self._setup.association_draft_inputs(),
        )

    async def _confirm(self, title: str, message: str, label: str) -> bool:
        dialog = ConfirmationDialog(title=title, message=message, confirm_label=label)
        self._confirmation = dialog
        self._confirmation_suspend = True
        try:
            accepted = await self.app.push_screen_wait(dialog)
            return accepted is True and self._confirmation is dialog
        finally:
            self._confirmation = None
            self._confirmation_suspend = False

    def _read_owners(self, include_runtime: bool) -> _Owners:
        models = managed_gguf_choices(self._artifact_service().list_installed())
        return _Owners(
            self._setup.repository.load(),
            self._runtime.repository.load() if include_runtime else RuntimeCatalog(),
            frozenset(item.reference for item in models),
        )

    async def _run(
        self,
        action: str,
        publication: _Publication,
        generation: int,
        draft: tuple[object, ...] | None,
    ) -> None:
        try:
            if action in {"reload", "recover"}:
                await self._load(action, generation, publication)
                return
            document = self._document
            if document is None or not self._current(generation, draft):
                return
            if action == "forget":
                row = document.find(self._entries.value)
                if row is not None:
                    await self._forget(row, document.revision, generation, publication)
                return
            model = self._selected_model()
            if model is None or draft is None:
                return
            if action == "remember":
                await self._remember(model, document, generation, draft, publication)
            else:
                row = document.find(model)
                if row is not None:
                    await self._recall(
                        row, document.revision, generation, draft, publication
                    )
        except LlamaCppAssociationDamaged as error:
            if self._current(generation):
                self._notice = str(error)
                self._recoverable = True
                self._document = None
        except (LlamaCppAssociationError, RuntimeRegistryError) as error:
            if self._current(generation):
                self._notice = str(error)
                if action in {"reload", "recover"}:
                    self._document = None
                    self._recoverable = False
        except (
            ArtifactError,
            RecoveryRequired,
            OSError,
            LlamaCppProfileError,
            ValueError,
        ):
            if self._current(generation):
                self._notice = (
                    "The setup could not be resolved. Reload its sources and try again."
                )
        except QueryError:
            return
        finally:
            publication.cancel()
            self._finish()

    async def _load(
        self, action: str, generation: int, publication: _Publication
    ) -> None:
        recovering = action == "recover"
        if recovering and not await self._confirm(
            "Recover saved setups",
            "Restore the previous validated saved setup revision?",
            "Recover",
        ):
            return
        if not self._current(generation):
            return
        if recovering:
            document = await asyncio.to_thread(
                self.repository.recover_previous, publication_scope=publication.publish
            )
        else:
            document = await asyncio.to_thread(self.repository.load)
        if self._current(generation):
            self._document = document
            self._recoverable = False
            self._follow_source = True
            self._notice = "Previous saved setups recovered." if recovering else ""

    def _finish(self) -> None:
        self._action = None
        self._publication = None
        self.refresh_owner_state()

    async def _forget(
        self,
        row: LlamaCppAssociation,
        revision: int,
        generation: int,
        publication: _Publication,
    ) -> None:
        if not await self._confirm(
            "Forget saved setup",
            f"Forget the saved setup for model {self._model_token(row.model_ref)}?",
            "Forget",
        ):
            return
        if self._current(generation) and self._entries.value == row.model_ref:
            document = await asyncio.to_thread(
                self.repository.forget,
                row.model_ref,
                expected_revision=revision,
                publication_scope=publication.publish,
            )
            if self._current(generation):
                self._document = document
                self._follow_source = True
                self._notice = "Setup forgotten."

    async def _remember(
        self,
        model: ArtifactRef,
        document: LlamaCppAssociationDocumentV1,
        generation: int,
        draft: tuple[object, ...],
        publication: _Publication,
    ) -> None:
        profile_id = self._setup.association_profile_id()
        include_runtime = self._include_runtime.value
        runtime = self._runtime.selected_ref() if include_runtime else None
        if include_runtime and runtime is None:
            raise LlamaCppAssociationError(
                "Choose a registered runtime or clear Remember selected runtime."
            )
        row = LlamaCppAssociation(model, profile_id, runtime)
        try:
            tuning = self._setup.tuning()
        except (LlamaCppProfileError, ValueError):
            tuning = None
        owners = await asyncio.to_thread(self._read_owners, include_runtime)
        if not self._current(generation, draft):
            return
        resolved = owners.resolve(row)
        if resolved.unresolved or (
            include_runtime and owners.runtimes.selected != runtime
        ):
            raise LlamaCppAssociationError(
                "A selected setup resource is unavailable. Reload the model, profile and runtime."
            )
        if tuning is None or resolved.tuning != tuning:
            raise LlamaCppAssociationError(
                "Save the tuning profile or reset its edits, then remember the setup."
            )
        if document.find(model) is not None:
            if not await self._confirm(
                "Replace saved setup",
                "Remember these references for the next recall?\n"
                + self._summary(row, owners.profiles, owners.runtimes),
                "Replace",
            ):
                return
            if not self._current(generation, draft):
                return
            latest = await asyncio.to_thread(self._read_owners, include_runtime)
            if latest != owners:
                raise LlamaCppAssociationConflict(_CHANGED)
        if self._current(generation, draft):
            updated = await asyncio.to_thread(
                self.repository.remember,
                row,
                expected_revision=document.revision,
                publication_scope=publication.publish,
            )
            if self._current(generation, draft):
                self._document = updated
                self._follow_source = True
                self._notice = "Setup remembered."

    async def _recall(
        self,
        row: LlamaCppAssociation,
        revision: int,
        generation: int,
        draft: tuple[object, ...],
        publication: _Publication,
    ) -> None:
        def resolve_current() -> _Owners:
            if self.repository.load().revision != revision:
                raise LlamaCppAssociationConflict(_CHANGED)
            return self._read_owners(row.runtime_ref is not None)

        owners = await asyncio.to_thread(resolve_current)
        if not self._current(generation, draft):
            return
        resolved = owners.resolve(row)
        if resolved.unresolved or resolved.tuning is None:
            raise LlamaCppAssociationError(
                "Setup unavailable. Check "
                + ", ".join(resolved.unresolved)
                + ", or forget this setup."
            )
        runtime_ref = row.runtime_ref
        if (
            runtime_ref is not None
            and self._runtime.available_revision != owners.runtimes.revision
        ):
            raise LlamaCppAssociationConflict(
                "Runtime selection changed. Reload and try again."
            )
        runtime_change = (
            runtime_ref is not None and self._runtime.selected_ref() != runtime_ref
        )
        changes = self._setup.association_tuning_changes(resolved.tuning)
        if changes or runtime_change:
            message = "Apply this setup to the next Start?\n" + self._summary(
                row, owners.profiles, owners.runtimes
            )
            if changes:
                message += "\nTuning changes: " + ", ".join(changes) + "."
            if not await self._confirm("Recall saved setup", message, "Recall"):
                return
            if not self._current(generation, draft):
                return
            latest = await asyncio.to_thread(resolve_current)
            if latest != owners:
                raise LlamaCppAssociationConflict(_CHANGED)
        if not self._current(generation, draft):
            return
        if runtime_ref is not None and runtime_change:
            catalog = await self._runtime.select_remembered_runtime(
                runtime_ref,
                expected_revision=owners.runtimes.revision,
                publication_scope=publication.publish,
            )
            if not self._current(generation, draft):
                return
            if not self._runtime.apply_remembered_runtime(catalog):
                raise LlamaCppAssociationConflict(_CHANGED)
        self._setup.apply_recalled_profile(
            owners.profiles, row.profile_id, resolved.tuning
        )
        self._notice = "Setup recalled for next Start."
