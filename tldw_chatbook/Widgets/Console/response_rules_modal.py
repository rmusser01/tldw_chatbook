"""One explicit-scope editor for private, non-executable response rules."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Checkbox,
    Input,
    Label,
    OptionList,
    Select,
    Static,
    TextArea,
)

from tldw_chatbook.Chat.response_rules.models import (
    RuleBinding,
    RuleCandidate,
    RuleLearningResult,
    RuleRevision,
    RuleScope,
    RuleValidation,
)
from tldw_chatbook.UI.Console_Modules.response_rules import reason_copy
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

if TYPE_CHECKING:
    from tldw_chatbook.Chat.response_rules.runtime import ResponseRuleRuntime
    from tldw_chatbook.Chat.response_rules.store import ResponseRuleStore


class ResponseRulesModal(SafeModalDismissMixin, ModalScreen[None]):
    """Testing creates an inactive revision; only reviewed Save changes a pin."""

    SAFE_MODAL_CONTENT = "#response-rules-dialog"
    BINDINGS = (("escape", "request_safe_cancel", "Close"),)

    def __init__(
        self, scope: RuleScope, store: ResponseRuleStore, runtime: ResponseRuleRuntime
    ) -> None:
        super().__init__()
        self.scope, self.store, self.runtime = scope, store, runtime
        self.session_id = runtime.chat_store.active_session_id
        self._scopes = (
            runtime.scopes(self.session_id)
            if self.session_id
            else (None, None, RuleScope("global", runtime.profile_id))
        )
        self.tested: RuleLearningResult | None = None
        self._rows = []
        self._selected = None
        self._binding = None
        self._expected = 0
        self._busy = False
        self._promoting = False
        self._dirty = False
        self._creating_new = False
        self._loaded_digest = None
        self._reload_generation = 0
        self._revisions_cache: dict[tuple[str, int], RuleRevision] = {}
        self._validations_cache: dict[tuple[str, int], RuleValidation | None] = {}
        self._local_bindings_cache: dict[str, RuleBinding] = {}

    def compose(self) -> ComposeResult:
        with Vertical(id="response-rules-dialog", classes="ds-panel"):
            yield Static("Response rules", classes="dialog-title")
            yield Static(
                "Local to this device. Examples test a rule; they do not guarantee every future answer.",
                id="rr-notice",
                markup=False,
            )
            yield Select(
                [
                    (label, str(index))
                    for index, label in enumerate(
                        ("Current Chat", "Workspace", "Global · this profile")
                    )
                    if self._scopes[index] is not None
                ],
                value=str(self._scopes.index(self.scope)),
                allow_blank=False,
                compact=True,
                id="rr-scope",
                classes="form-select",
            )
            with VerticalScroll(id="rr-body"):
                yield OptionList(id="rr-rules")
                with Horizontal(id="rr-rule-actions", classes="rr-rule-actions"):
                    yield Button("Disable here", id="rr-disable", compact=True)
                    yield Button("Exclude here", id="rr-exclude", compact=True)
                    yield Button("Remove override", id="rr-delete", compact=True)
                    yield Button("Promote…", id="rr-promote", compact=True)
                yield Static("", id="rr-details", markup=False)
                yield Label("Title", classes="form-label")
                yield Input(id="rr-title", classes="form-input")
                yield Label("Applies to", classes="form-label")
                yield Select(
                    [
                        ("Every answer", "always"),
                        ("When these conditions apply", "semantic"),
                    ],
                    value="always",
                    allow_blank=False,
                    id="rr-applicability",
                    classes="form-select",
                )
                yield Input(
                    placeholder="Applicability conditions",
                    id="rr-app-criteria",
                    classes="form-input",
                )
                yield Label("Check", classes="form-label")
                yield Select(
                    [
                        ("Must include text", "include"),
                        ("Must exclude text", "exclude"),
                        ("Required headings", "headings"),
                        ("Judge these criteria", "semantic"),
                    ],
                    value="include",
                    allow_blank=False,
                    id="rr-detector",
                    classes="form-select",
                )
                yield TextArea(id="rr-criteria", classes="form-textarea")
                yield Static(
                    "One literal or heading per line; semantic checks use the whole criteria text.",
                    markup=False,
                )
                yield Checkbox("Match exact letter case", id="rr-case")
                yield Label("Correction guidance", classes="form-label")
                yield TextArea(id="rr-feedback", classes="form-textarea")
                yield Label(
                    "Replacement example (only when needed)", classes="form-label"
                )
                messages = (
                    self.runtime.chat_store.read_only_messages_for_session(
                        self.session_id
                    )
                    if self.session_id
                    else ()
                )
                yield Select(
                    [
                        ("Completed answer " + str(i + 1), m.id)
                        for i, m in enumerate(messages)
                        if m.role.value == "assistant"
                        and m.status == "complete"
                        and m.content
                        and not m.generation_metadata
                    ],
                    prompt="Use original example",
                    id="rr-example",
                    classes="form-select",
                )
                yield Label("Promote the reviewed revision to", classes="form-label")
                yield Select(
                    [
                        (label, str(i))
                        for i, label in ((1, "Workspace"), (2, "Global · this profile"))
                        if self._scopes[i] is not None
                    ],
                    value="2",
                    allow_blank=False,
                    id="rr-promote-scope",
                    classes="form-select",
                )
                yield Static("", id="rr-examples", markup=False)
            yield Static("", id="rr-status", markup=False)
            with Horizontal(classes="rr-actions dialog-buttons"):
                yield Button("+ New rule", id="rr-new", compact=True)
                yield Button("Test", id="rr-test", compact=True)
                yield Button(
                    "Save — Test first",
                    id="rr-save",
                    variant="primary",
                    disabled=True,
                    compact=True,
                )
                yield Button("Close", id="rr-close", compact=True)

    async def on_mount(self) -> None:
        await self._reload()

    def _current_scope(self) -> bool:
        if not self.runtime.profile_current():
            return False
        if self.scope.kind == "global":
            return self.scope == RuleScope("global", self.runtime.profile_id)
        try:
            return bool(
                self.session_id
                and self.runtime.chat_store.active_session_id == self.session_id
                and self.runtime.scopes(self.session_id) == self._scopes
            )
        except (KeyError, StopIteration):
            return False

    def _status(self, text: str) -> None:
        # is_mounted never resets; a write can settle while Textual removes
        # the dialog's children, and a removed line needs no repaint.
        for status in self.query("#rr-status").results(Static):
            status.update(text)

    def _fetch_rule_metadata(
        self,
        revision_keys: tuple[tuple[str, int], ...],
    ) -> tuple[
        dict[tuple[str, int], RuleRevision],
        dict[tuple[str, int], RuleValidation | None],
    ]:
        revisions: dict[tuple[str, int], RuleRevision] = {}
        validations: dict[tuple[str, int], RuleValidation | None] = {}
        for rule_id, rev in revision_keys:
            try:
                revisions[(rule_id, rev)] = self.store.get_revision(rule_id, rev)
            except KeyError:
                pass
            validations[(rule_id, rev)] = self.store.get_validation(rule_id, rev)
        return revisions, validations

    async def _reload(self, *, selected_rule: RuleRevision | None = None) -> None:
        definition = None
        if self._selected is not None and self.query("#rr-title"):
            try:
                definition = self._candidate().candidate_digest()
            except ValueError:
                if selected_rule is None:
                    return
        self._reload_generation += 1
        generation, selected_scope = self._reload_generation, self.scope
        bindings = []
        for scope in self._scopes[self._scopes.index(selected_scope) :]:
            if scope is not None:
                bindings.extend(
                    await self.runtime.run_db_call(self.store.list_bindings, scope)
                )
        drafts = await self.runtime.run_db_call(self.store.list_drafts, selected_scope)
        rows = [(b, None) for b in bindings if b.scope == selected_scope]
        local = {b.rule_id for b, _ in rows}
        for binding in bindings:
            if binding.scope != selected_scope and binding.rule_id not in local:
                rows.append((binding, None))
                local.add(binding.rule_id)
        rows += [(None, d) for d in drafts]
        revision_keys_set: set[tuple[str, int]] = set()
        for binding, draft in rows:
            if binding is not None and binding.revision is not None:
                revision_keys_set.add((binding.rule_id, binding.revision))
            elif draft is not None and draft.rule is not None:
                revision_keys_set.add((draft.rule.rule_id, draft.rule.revision))
        revisions_cache, validations_cache = await self.runtime.run_db_call(
            self._fetch_rule_metadata, tuple(sorted(revision_keys_set))
        )
        option_nodes = self.query("#rr-rules")
        detail_nodes = self.query("#rr-details")
        if (
            not self.is_attached
            or not option_nodes
            or not detail_nodes
            or generation != self._reload_generation
            or selected_scope != self.scope
            or not self._current_scope()
        ):
            return
        current_definition = None
        if definition is not None or selected_rule is not None:
            try:
                current_definition = self._candidate().candidate_digest()
            except ValueError:
                pass  # An invalid newer draft still belongs to this editor.
        if (
            definition is not None
            and current_definition != definition
            and selected_rule is None
        ):
            return
        # A completed mutation must reconcile its saved identity/CAS even when
        # the editor now contains a newer draft. Only field replacement differs.
        preserve_editor = (
            selected_rule is not None
            and current_definition != selected_rule.candidate.candidate_digest()
        )
        self._creating_new = False
        self._revisions_cache = revisions_cache
        self._validations_cache = validations_cache
        self._local_bindings_cache = {
            b.rule_id: b for b in bindings if b.scope == self.scope
        }
        self._rows = rows
        options = option_nodes.first(OptionList)
        options.clear_options()
        for binding, draft in self._rows:
            if binding is not None:
                label = f"{binding.state} · {binding.scope.kind} · revision {binding.revision}"
                rev = (
                    self._revisions_cache.get((binding.rule_id, binding.revision))
                    if binding.revision is not None
                    else None
                )
                if rev is not None:
                    label = rev.candidate.title + " · " + label
                else:
                    label = "Missing revision · " + label
            else:
                label = "Inactive draft · " + (
                    draft.rule.candidate.title
                    if draft.rule
                    else reason_copy(draft.reason)
                )
            from rich.text import Text

            options.add_option(Text(label))
        if self._rows:
            selected = next(
                (
                    index
                    for index, (binding, _draft) in enumerate(self._rows)
                    if selected_rule is not None
                    and binding is not None
                    and binding.rule_id == selected_rule.rule_id
                    and binding.revision == selected_rule.revision
                ),
                0,
            )
            options.highlighted = selected
            self._load_row(selected, preserve_editor=preserve_editor)
        else:
            self._selected = None
            self._binding = None
            self._expected = 0
            detail_nodes.first(Static).update(
                "No rules in this scope. Use /rule <problem> after a completed answer, or click New rule."
            )
            self._buttons()

    def _load_row(self, index: int, *, preserve_editor: bool = False) -> None:
        self._creating_new = False
        binding, draft = self._rows[index]
        self._binding = (
            binding if binding is not None and binding.scope == self.scope else None
        )
        self._expected = self._binding.binding_revision if self._binding else 0
        if binding is not None and binding.revision is not None:
            rule = self._revisions_cache.get((binding.rule_id, binding.revision))
        else:
            rule = draft.rule if draft else None
        self._selected, self.tested = rule, None
        if rule is None:
            self.query_one("#rr-details", Static).update(
                "Excluded here."
                if binding is not None and binding.state == "excluded"
                else reason_copy(
                    draft.reason if draft else "original_evidence_unavailable"
                )
            )
            self._buttons()
            return
        candidate = rule.candidate
        if self._binding is None:
            self._binding = self._local_bindings_cache.get(rule.rule_id)
            self._expected = self._binding.binding_revision if self._binding else 0
        self._loaded_digest = candidate.candidate_digest()
        if not preserve_editor:
            self.query_one("#rr-title", Input).value = candidate.title
            self.query_one(
                "#rr-applicability", Select
            ).value = candidate.applicability.kind
            self.query_one("#rr-app-criteria", Input).value = (
                candidate.applicability.criteria or ""
            )
            self.query_one("#rr-detector", Select).value = candidate.detector.kind
            self.query_one("#rr-criteria", TextArea).load_text(
                candidate.detector.criteria or "\n".join(candidate.detector.literals)
            )
            self.query_one(
                "#rr-case", Checkbox
            ).value = candidate.detector.case_sensitive
            self.query_one("#rr-feedback", TextArea).load_text(candidate.feedback)
        inherited = binding is not None and binding.scope != self.scope
        self.query_one("#rr-details", Static).update(
            f"{'Inherited' if inherited else 'Local'} · revision {rule.revision}. Edits create an inactive revision until Test and Save."
        )
        if draft is None:
            # Only this selected scope exposes private calibration examples.
            # A promoted definition does not expose its source Chat's fixtures.
            draft = next(
                (
                    d
                    for _, d in self._rows
                    if d is not None
                    and d.rule is not None
                    and (d.rule.rule_id, d.rule.revision)
                    == (rule.rule_id, rule.revision)
                ),
                None,
            )
        if preserve_editor:
            self.query_one("#rr-examples", Static).update(
                f"Saved revision {rule.revision} remains selected. "
                "Your newer edits are untested; Test before Save."
            )
        else:
            self._show_examples(draft)
        self._buttons()

    def _candidate(self) -> RuleCandidate:
        app = str(self.query_one("#rr-applicability", Select).value)
        detector = str(self.query_one("#rr-detector", Select).value)
        criteria = self.query_one("#rr-criteria", TextArea).text
        return RuleCandidate.model_validate(
            {
                "title": self.query_one("#rr-title", Input).value,
                "applicability": {
                    "kind": app,
                    **(
                        {"criteria": self.query_one("#rr-app-criteria", Input).value}
                        if app == "semantic"
                        else {}
                    ),
                },
                "detector": {
                    "kind": detector,
                    "case_sensitive": self.query_one("#rr-case", Checkbox).value,
                    **(
                        {"criteria": criteria}
                        if detector == "semantic"
                        else {
                            "literals": tuple(
                                line for line in criteria.splitlines() if line.strip()
                            )
                        }
                    ),
                },
                "feedback": self.query_one("#rr-feedback", TextArea).text,
            }
        )

    def _show_examples(self, result: RuleLearningResult | None) -> None:
        lines = []
        validation = (
            result.validation
            if result is not None
            else (
                self._validations_cache.get(
                    (self._selected.rule_id, self._selected.revision)
                )
                if self._selected is not None
                else None
            )
        )
        if validation is not None:
            for case in validation.case_results:
                lines.append(
                    f"{case.case_type.replace('_', ' ')}: {case.check.verdict or 'unavailable'}"
                )
                inputs = (
                    result.fixtures.get(case.case_id) if result is not None else None
                )
                if inputs is not None:
                    lines.extend(
                        (
                            "Request: " + inputs.request_text,
                            "Answer: " + inputs.response_text,
                            "Evidence: "
                            + (
                                "complete" if inputs.evidence_complete else "incomplete"
                            ),
                        )
                    )
        if result is not None and result.reason not in {"tested", "validation_reused"}:
            lines.append(reason_copy(result.reason))
        self.query_one("#rr-examples", Static).update(
            "\n".join(lines)
            or "Recorded examples are unavailable. Choose a replacement completed answer and Test."
        )

    def _start_new_rule(self) -> None:
        self._creating_new = True
        self._selected = None
        self._binding = None
        self._expected = 0
        self.tested = None
        self._loaded_digest = None
        self.query_one("#rr-title", Input).value = ""
        self.query_one("#rr-applicability", Select).value = "always"
        self.query_one("#rr-app-criteria", Input).value = ""
        self.query_one("#rr-detector", Select).value = "include"
        self.query_one("#rr-criteria", TextArea).load_text("")
        self.query_one("#rr-case", Checkbox).value = False
        self.query_one("#rr-feedback", TextArea).load_text("")
        self.query_one("#rr-details", Static).update(
            "New rule draft. Fill in title, check, and correction guidance, then Test and Save."
        )
        self.query_one("#rr-examples", Static).update(
            "Choose a completed answer (or use the latest one) and press Test to verify this rule before Save."
        )
        self._status("Creating a new rule.")
        self._buttons()
        title_input = self.query_one("#rr-title", Input)
        title_input.focus()
        title_input.scroll_visible(animate=False)

    async def _test_new_rule(
        self,
        candidate: RuleCandidate,
        *,
        example_message_id: str | None = None,
    ) -> RuleLearningResult:
        assert self.session_id is not None
        runtime = self.runtime
        if (
            runtime.state(self.session_id).phase != "idle"
            or runtime.controller.run_state_for(self.session_id).is_stop_allowed
        ):
            return RuleLearningResult("inactive", None, None, {}, "active_run")
        try:
            source = runtime._source(self.session_id, message_id=example_message_id)
            inputs = runtime._capture_input(source)
        except (KeyError, ValueError, StopIteration):
            return RuleLearningResult(
                "inactive", None, None, {}, "no_eligible_response"
            )
        runtime._project(self.session_id, phase="testing", reason="")
        try:
            resolution = await runtime.controller.provider_gateway.resolve_for_send(
                runtime.controller._provider_selection_for_session(self.session_id)
            )
            result = await runtime._owned(
                self.session_id,
                runtime.builder.validate_edit(
                    source,
                    candidate,
                    candidate.title,
                    inputs,
                    None,
                    resolution=resolution,
                    current=lambda: runtime.acceptance_current(source),
                    cases=None,
                ),
            )
            if result.rule is not None and runtime.acceptance_current(source):
                await runtime.run_db_call(
                    self.store.save_draft,
                    self.scope,
                    source,
                    result,
                    complaint=candidate.title,
                    current=lambda: runtime.acceptance_current(source),
                    admission_lock=runtime._lock,
                )
            runtime._project(
                self.session_id, phase="idle", learning=result, reason=result.reason
            )
            return result
        except Exception:  # noqa: BLE001 -- preserve editor draft on helper failure
            return RuleLearningResult("inactive", None, None, {}, "helper_unavailable")
        finally:
            if runtime.state(self.session_id).phase == "testing":
                runtime._project(self.session_id, phase="idle")

    def _buttons(self) -> None:
        # Owned workers can finish while Textual removes the dialog's children.
        # The durable mutation remains valid; a removed view needs no repaint.
        if not self.query("#rr-test"):
            return
        is_global = self.scope.kind == "global"
        self.query_one("#rr-new", Button).disabled = self._busy
        self.query_one("#rr-test", Button).disabled = (
            self._busy
            or (self._selected is None and not self._creating_new)
            or self.session_id is None
        )
        self.query_one("#rr-disable", Button).disabled = (
            self._busy or self._selected is None
        )
        exclude_btn = self.query_one("#rr-exclude", Button)
        exclude_btn.disabled = self._busy or self._selected is None or is_global
        exclude_btn.tooltip = (
            "Global rules cannot be excluded from a broader scope; disable or remove them instead."
            if is_global
            else "Exclude an inherited rule in this scope."
        )
        promote_btn = self.query_one("#rr-promote", Button)
        promote_btn.disabled = self._busy or self._selected is None or is_global
        promote_btn.tooltip = (
            "Global rules already apply to the whole profile."
            if is_global
            else "Promote this reviewed revision to a broader scope."
        )
        self.query_one("#rr-delete", Button).disabled = (
            self._busy or self._binding is None
        )
        can_save = (
            not self._busy
            and self.tested is not None
            and self.tested.reason in {"tested", "validation_reused"}
        )
        save_btn = self.query_one("#rr-save", Button)
        save_btn.disabled = not can_save
        save_btn.label = "Save" if can_save else "Save — Test first"
        self.query_one("#rr-disable", Button).label = (
            "Enable here"
            if self._binding is not None and self._binding.state != "enabled"
            else "Disable here"
        )

    @on(OptionList.OptionSelected, "#rr-rules")
    def select_rule(self, event: OptionList.OptionSelected) -> None:
        if self._has_unsaved():
            self._status(
                "Your unsaved edits are retained. Save them or close and discard before choosing another rule."
            )
            return
        if not self._busy:
            self._load_row(event.option_index)

    def _has_unsaved(self) -> bool:
        if self._creating_new:
            if not self.query("#rr-title"):
                return False
            return any(
                (
                    self.query_one("#rr-title", Input).value.strip(),
                    self.query_one("#rr-app-criteria", Input).value.strip(),
                    self.query_one("#rr-criteria", TextArea).text.strip(),
                    self.query_one("#rr-feedback", TextArea).text.strip(),
                )
            )
        if self._selected is None:
            return False
        try:
            return self._candidate().candidate_digest() != self._loaded_digest
        except ValueError:
            return True

    @on(Select.Changed, "#rr-scope")
    async def change_scope(self, event: Select.Changed) -> None:
        if not self.is_mounted or event.value is Select.NULL:
            return
        scope = self._scopes[int(str(event.value))]
        if scope != self.scope and not self._busy:
            if self._has_unsaved():
                self.query_one("#rr-scope", Select).value = str(
                    self._scopes.index(self.scope)
                )
                self._status(
                    "Your unsaved edits are retained. Save them or close and discard before changing scope."
                )
                return
            self.scope = scope
            self.tested = None
            await self._reload()

    @on(Button.Pressed)
    def action_pressed(self, event: Button.Pressed) -> None:
        if event.button.id and event.button.id.startswith("rr-"):
            event.stop()
            self.run_worker(
                self._action(event.button.id[3:]),
                group="response-rule-editor",
                exclusive=False,
            )

    async def _action(self, action: str) -> None:
        if action == "close":
            await self.request_safe_cancel(source="button")
            return
        if not self.is_mounted or not self.is_attached or not self.query("#rr-body"):
            return
        if self._busy:
            return
        if action == "new":
            if self._has_unsaved():
                self._status(
                    "Your unsaved edits are retained. Save them or close and discard before creating a new rule."
                )
                return
            self._start_new_rule()
            return
        if action in {"promote", "exclude"} and self.scope.kind == "global":
            return
        if action in {"test", "save"} and (
            self.session_id is None
            or self.runtime.chat_store.active_session_id != self.session_id
        ):
            self._status(
                "Open a Chat and choose a completed answer to Test an edited rule."
            )
            return
        if not self._current_scope():
            self._status(
                "The Chat or Workspace changed. Close this dialog and reopen it; your edits are retained here."
            )
            return
        rule = self._selected
        if rule is None and not (self._creating_new and action in {"test", "save"}):
            return
        if action == "promote":
            assert rule is not None
            destinations = self.query("#rr-promote-scope")
            if not destinations:
                return
            destination = self._scopes[int(str(destinations.first(Select).value))]
            dest_bindings = await self.runtime.run_db_call(
                self.store.list_bindings, destination
            )
            existing = next(
                (b for b in dest_bindings if b.rule_id == rule.rule_id),
                None,
            )
            expected = existing.binding_revision if existing else 0

            async def claim() -> None:
                # Confirm claims the manager before the dialog closes, so no
                # Escape or Ctrl+Q lands between the answer and the write; the
                # write runs below, in this worker, not in the dialog's
                # button handler (TASK-38980).
                self._busy = self._promoting = True
                self._buttons()
                self._status(
                    f"Promoting revision {rule.revision} to {destination.kind}…"
                )

            # _action always runs in the manager's worker (action_pressed).
            if not await self.app.push_screen_wait(
                ConfirmationDialog(
                    title="Promote response rule",
                    message=f"Promote revision {rule.revision} to {destination.kind}?\n\n{rule.candidate.title}\nApplies: {rule.candidate.applicability.kind}\n{rule.candidate.applicability.criteria or ''}\nCheck: {rule.candidate.detector.kind}\n{rule.candidate.detector.criteria or chr(10).join(rule.candidate.detector.literals)}\nCorrection: {rule.candidate.feedback}\n\nThis changes future checks in that scope. Private source text and examples are not copied.",
                    confirm_label="Promote revision",
                    cancel_label="Cancel",
                    confirm_callback=claim,
                )
            ):
                return
        self._busy = True
        self._buttons()
        try:
            if action == "promote":
                if not self._current_scope():
                    self._status("Scope changed. Promotion was cancelled.")
                    return
                try:
                    await self.runtime.run_db_call(
                        self.store.promote,
                        rule.rule_id,
                        rule.revision,
                        destination,
                        expected_binding_revision=expected,
                        current=self._current_scope,
                    )
                    self._status(
                        "Reviewed revision promoted. Private examples remain in their original scope."
                    )
                except ValueError as exc:
                    self._status(reason_copy(str(exc)))
                except Exception:  # noqa: BLE001 - retain editor text and the existing saved binding.
                    self._status(
                        "Couldn't promote: the binding changed or saving failed. Review and try again."
                    )
            elif action == "test":
                candidate = self._candidate()
                self.tested = None
                self._status("Testing rule…")
                example = self.query_one("#rr-example", Select).value
                example_id = None if example is Select.NULL else str(example)
                if self._creating_new:
                    self.tested = await self._test_new_rule(
                        candidate, example_message_id=example_id
                    )
                else:
                    assert rule is not None
                    self.tested = await self.runtime.test_edit(
                        self.session_id,
                        self.scope,
                        rule.rule_id,
                        rule.revision,
                        candidate,
                        example_message_id=example_id,
                    )
                self._show_examples(self.tested)
                self._status(reason_copy(self.tested.reason))
            elif action == "save":
                result = self.tested
                if (
                    result is None
                    or result.rule is None
                    or result.validation is None
                    or self._candidate().candidate_digest()
                    != result.rule.candidate.candidate_digest()
                ):
                    self._status(
                        "The definition changed after testing. Test again before Save."
                    )
                    return
                await self.runtime.activate_tested(
                    result, self.scope, expected_binding_revision=self._expected
                )
                await self._reload(selected_rule=result.rule)
                if self._selected != result.rule or not self.query("#rr-title"):
                    return
                if self._has_unsaved():
                    self.tested = None
                    self._status(
                        f"Revision {result.rule.revision} saved. Newer edits remain untested."
                    )
                else:
                    self.tested = result
                    self._show_examples(result)
                    self._status("Rule active · tested against examples.")
            elif action in {"disable", "exclude"}:
                state = (
                    (
                        "enabled"
                        if self._binding is not None
                        and self._binding.state != "enabled"
                        else "disabled"
                    )
                    if action == "disable"
                    else "excluded"
                )
                await self.runtime.run_db_call(
                    self.store.set_binding,
                    RuleBinding(
                        self.scope,
                        rule.rule_id,
                        rule.revision,
                        state,
                        self._expected + 1,
                    ),
                    expected_binding_revision=self._expected,
                    current=self._current_scope,
                )
                await self._reload(selected_rule=rule)
                self._status(
                    "Enabled here."
                    if state == "enabled"
                    else (
                        "Disabled here."
                        if state == "disabled"
                        else "Excluded here; broader bindings remain unchanged."
                    )
                )
            elif action == "delete":
                assert rule is not None
                await self.runtime.run_db_call(
                    self.store.delete_binding,
                    self.scope,
                    rule.rule_id,
                    expected_binding_revision=self._expected,
                    current=self._current_scope,
                )
                await self._reload()
                self._status("Local override removed. Inherited rules may apply again.")
        except ValueError as exc:
            self._status(reason_copy(str(exc)))
        except Exception:  # noqa: BLE001 - retain editor text and the existing saved binding.
            self._status(
                "Couldn't save or test: the definition is invalid, its source/binding changed, or storage is unavailable. Your edits are retained; review and try again."
            )
        finally:
            self._busy = self._promoting = False
            from tldw_chatbook.Widgets.quit_while_working import forget_quit_refusal

            forget_quit_refusal(self)
            if self.is_mounted:
                self._buttons()

    async def _perform_safe_cancel(self, *, source: str) -> None:
        if self._promoting:
            self._status(
                "The revision is still being promoted. The manager stays open until it finishes."
            )
            return
        if self._busy:
            self.runtime.cancel(self.session_id, "cancelled")
            self._status("Testing stopped. Your edits are retained.")
            return
        changed = self._has_unsaved()
        if changed:

            async def discard() -> None:
                self.app.call_after_refresh(self.dismiss_safe_once, None)

            await self.app.push_screen(
                ConfirmationDialog(
                    title="Keep editing?",
                    message="Closing discards the unsaved editor text. Tested inactive drafts stay in this scope.",
                    confirm_label="Discard edits",
                    cancel_label="Keep editing",
                    confirm_callback=discard,
                )
            )
            return
        self.dismiss_safe_once(None)

    async def confirm_quit(self) -> bool:
        """Answer Ctrl+Q as Escape does (TASK-38747).

        A test, save, pin change (Disable, Exclude, Delete local pin) or
        confirmed Promote in flight refuses: Escape stops a test and stays
        (TASK-38980 runs Promote's write in the manager, so it counts too).
        Unsaved editor text asks before quitting discards it.

        Returns:
            True to let the quit proceed; False to stay.
        """
        if self._busy:
            from tldw_chatbook.Widgets.quit_while_working import (
                refuse_quit_while_working,
            )

            return await refuse_quit_while_working(
                self, "The response rule change is still being tested or saved."
            )
        if not self._has_unsaved():
            return True
        from tldw_chatbook.Widgets.confirmation_dialog import (
            confirm_quit_discarding_edits,
        )

        return await confirm_quit_discarding_edits(
            self, "Your edits to this response rule are not saved."
        )
