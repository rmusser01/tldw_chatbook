"""Personas workbench policy-rules editor (workspace-assistant-defaults).

A list + mini-form CRUD editor over a persona's ``policy_rules`` — the
narrowing-only tool policy carried by local persona records (ADR-325).
Follows the ``settings_agents_panel`` list/form idiom, but owns no storage:
every mutation posts ``PersonaPolicyRulesChanged`` and the screen persists
through the persona service's existing update flow.

Deny-by-default contract (controller ruling, Task 7 review): the moment the
rule set contains at least one ALLOW rule, a visible warning Static explains
that every tool of that kind not named as allowed is un-advertised —
including runtime/builtin tools such as ``spawn_subagent``. The warning is
recomputed on every rules change (load, save, delete).
"""

from __future__ import annotations

from typing import Any

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import (
    Button,
    Checkbox,
    Input,
    Label,
    ListItem,
    ListView,
    Select,
    Static,
)

from tldw_chatbook.Character_Chat.local_character_persona_service import (
    normalize_policy_rules,
)
from tldw_chatbook.Widgets.status_line import set_status_line

#: The one ruled warning copy. Names spawn_subagent explicitly because it is
#: the runtime/builtin tool users most often lose without noticing.
DENY_BY_DEFAULT_WARNING = (
    "Allow rules active: tools of this kind not listed as allowed are "
    "un-advertised (including spawn_subagent and other runtime/builtin "
    "tools — name them in a rule to re-admit)."
)

_VALID_KINDS = ("mcp_tool", "skill")
_KIND_OPTIONS: tuple[tuple[str, str], ...] = (
    ("Tools (built-in, local & MCP)", "mcp_tool"),
    ("Skills", "skill"),
)
_KIND_LABELS: dict[str, str] = {
    "mcp_tool": "Tools",
    "skill": "Skills",
}
_DEFAULT_KIND = "mcp_tool"


class PersonaPolicyRulesChanged(Message):
    """Posted on every committed rules mutation; carries the full rule list."""

    def __init__(self, rules: list[dict[str, Any]]) -> None:
        super().__init__()
        self.rules = list(rules)


class PersonasPolicyRulesEditor(Vertical):
    """List + mini-form editor over one persona's policy_rules list."""

    BUNDLED_CSS = """
    PersonasPolicyRulesEditor {
        height: auto;
        margin-top: $ds-space-stack;
    }

    PersonasPolicyRulesEditor #personas-policy-subtitle {
        height: auto;
        color: $ds-text-muted;
        margin-bottom: $ds-space-stack;
    }

    PersonasPolicyRulesEditor #personas-policy-warning {
        height: auto;
        color: $ds-status-warning-readable;
        margin-bottom: $ds-space-stack;
    }

    PersonasPolicyRulesEditor #personas-policy-posture {
        height: auto;
        color: $ds-text-muted;
        margin-bottom: $ds-space-stack;
    }

    PersonasPolicyRulesEditor #personas-policy-rules-list {
        height: auto;
        max-height: $ds-size-8;
        margin-bottom: $ds-space-stack;
    }

    PersonasPolicyRulesEditor #personas-policy-status {
        height: auto;
        color: $ds-text-muted;
    }
    """

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("id", "personas-policy-rules-editor")
        super().__init__(**kwargs)
        self._rules: list[dict[str, Any]] = []
        self._selected_index: int | None = None

    def compose(self) -> ComposeResult:
        yield Static("Tool policy rules", classes="destination-section")
        yield Static(
            "Narrowing only — rules restrict tools but never grant new access.",
            id="personas-policy-subtitle",
            markup=False,
        )
        warning = Static(
            DENY_BY_DEFAULT_WARNING,
            id="personas-policy-warning",
            markup=False,
        )
        warning.display = False
        yield warning
        yield Static("", id="personas-policy-posture", markup=False)
        yield ListView(id="personas-policy-rules-list")
        with Vertical():
            with Horizontal(classes="ds-field-row"):
                yield Label("Kind", classes="form-label")
                yield Select(
                    _KIND_OPTIONS,
                    value=_DEFAULT_KIND,
                    allow_blank=False,
                    compact=True,
                    id="personas-policy-kind",
                )
            with Horizontal(classes="ds-field-row"):
                yield Label("Name", classes="form-label")
                yield Input(
                    placeholder="exact tool/skill name",
                    id="personas-policy-name",
                )
            with Horizontal(classes="ds-field-row"):
                yield Label("Mode", classes="form-label")
                yield Checkbox(
                    "Allowlist this tool (hides all other tools of this kind)",
                    value=False,
                    id="personas-policy-allowed",
                )
            with Horizontal(classes="ds-field-row"):
                yield Label("Require confirmation", classes="form-label")
                yield Checkbox(
                    "Prompt before running this tool",
                    value=False,
                    id="personas-policy-confirm",
                )
            with Horizontal(classes="ds-field-row"):
                yield Label("Max calls/turn", classes="form-label")
                yield Input(
                    placeholder="blank = no cap",
                    id="personas-policy-caps",
                )
            with Horizontal(classes="ds-field-row"):
                yield Button("New", id="personas-policy-new")
                yield Button("Save", variant="primary", id="personas-policy-save")
                yield Button("Delete", variant="error", id="personas-policy-delete")
        yield Static("", id="personas-policy-status", markup=False)

    def on_mount(self) -> None:
        self._sync_warning()
        self._sync_posture_preview()

    # -- data push ---------------------------------------------------------

    def show_rules(self, rules: list[dict[str, Any]] | None) -> None:
        """Replace the edited rule list (normalized) and reset the form."""
        self._rules = normalize_policy_rules(rules)
        self._selected_index = None
        self._reload_list()
        self._clear_form()
        self._sync_warning()
        self._sync_posture_preview()
        self._set_status("")

    def clear_rules(self) -> None:
        """Clear the editor (no selection / non-persona kinds)."""
        self.show_rules(None)

    def has_unsaved_inputs(self) -> bool:
        """Return whether the mini-form holds uncommitted rule edits."""
        if not self.is_mounted:
            return False
        try:
            kind = self._current_kind()
            name = self.query_one("#personas-policy-name", Input).value.strip()
            allowed = self.query_one("#personas-policy-allowed", Checkbox).value
            confirm = self.query_one("#personas-policy-confirm", Checkbox).value
            caps_raw = self.query_one("#personas-policy-caps", Input).value.strip()
        except Exception:
            return False
        if self._selected_index is not None and 0 <= self._selected_index < len(
            self._rules
        ):
            rule = self._rules[self._selected_index]
            saved_caps = (
                ""
                if rule.get("max_calls_per_turn") is None
                else str(rule.get("max_calls_per_turn"))
            )
            return (
                kind != str(rule.get("rule_kind") or _DEFAULT_KIND)
                or name != str(rule.get("rule_name") or "")
                or allowed != bool(rule.get("allowed", True))
                or confirm != bool(rule.get("require_confirmation"))
                or caps_raw != saved_caps
            )
        return bool(name or caps_raw or allowed or confirm)

    # -- internals ----------------------------------------------------------

    def _current_kind(self) -> str:
        raw = self.query_one("#personas-policy-kind", Select).value
        return "" if raw is Select.NULL else str(raw).strip()

    def _reload_list(self) -> None:
        try:
            list_view = self.query_one("#personas-policy-rules-list", ListView)
        except Exception:
            return
        list_view.clear()
        for rule in self._rules:
            verb = "allow" if rule.get("allowed", True) else "deny"
            extras: list[str] = []
            if rule.get("require_confirmation"):
                extras.append("confirm")
            if rule.get("max_calls_per_turn") is not None:
                extras.append(f"cap {rule['max_calls_per_turn']}")
            suffix = f" ({', '.join(extras)})" if extras else ""
            kind_label = _KIND_LABELS.get(
                str(rule.get("rule_kind") or ""), str(rule.get("rule_kind") or "")
            )
            list_view.append(
                ListItem(
                    Static(
                        f"{kind_label}: {rule.get('rule_name')} → {verb}{suffix}",
                        markup=False,
                    )
                )
            )

    def _clear_form(self) -> None:
        self.query_one("#personas-policy-kind", Select).value = _DEFAULT_KIND
        self.query_one("#personas-policy-name", Input).value = ""
        self.query_one("#personas-policy-allowed", Checkbox).value = False
        self.query_one("#personas-policy-confirm", Checkbox).value = False
        self.query_one("#personas-policy-caps", Input).value = ""

    def _set_status(self, text: str) -> None:
        set_status_line(self, "#personas-policy-status", text)

    def _sync_warning(self) -> None:
        """Recompute active and proactive pre-save deny-by-default warnings."""
        try:
            warning = self.query_one("#personas-policy-warning", Static)
            form_allowed = self.query_one("#personas-policy-allowed", Checkbox).value
            form_kind = self._current_kind()
        except Exception:
            return
        saved_allow_kinds = [
            kind
            for kind in _VALID_KINDS
            if any(
                rule.get("rule_kind") == kind and rule.get("allowed", True)
                for rule in self._rules
            )
        ]
        if saved_allow_kinds:
            kind_names = " & ".join(_KIND_LABELS[kind] for kind in saved_allow_kinds)
            warning.update(
                f"Allow rules active ({kind_names}): tools of this kind not "
                "listed as allowed are un-advertised (including spawn_subagent "
                "and other runtime/builtin tools — name them in a rule to re-admit)."
            )
            warning.display = True
        elif form_allowed:
            kind_name = _KIND_LABELS.get(form_kind, "this kind")
            warning.update(
                f"Saving an Allow rule enables deny-by-default for {kind_name}: "
                "all other tools of this kind not listed as allowed will be "
                "un-advertised (including spawn_subagent and other runtime/builtin "
                "tools)."
            )
            warning.display = True
        else:
            warning.update(DENY_BY_DEFAULT_WARNING)
            warning.display = False

    def _sync_posture_preview(self) -> None:
        """Render a compact live summary of effective policy posture per kind."""
        try:
            posture = self.query_one("#personas-policy-posture", Static)
        except Exception:
            return
        if not self._rules:
            posture.update(
                "Effective posture: no restrictions (all Tools and Skills follow normal permissions)."
            )
            return
        parts: list[str] = []
        for kind in _VALID_KINDS:
            kind_rules = [r for r in self._rules if r.get("rule_kind") == kind]
            if not kind_rules:
                parts.append(f"{_KIND_LABELS[kind]}: default")
                continue
            allowed = [r for r in kind_rules if r.get("allowed", True)]
            denied = [r for r in kind_rules if not r.get("allowed", True)]
            if allowed:
                names = ", ".join(self._format_rule_chip(r) for r in allowed)
                detail = f"allowlist only ({names})"
                if denied:
                    deny_names = ", ".join(str(r.get("rule_name")) for r in denied)
                    detail += f"; denied: {deny_names}"
            else:
                deny_names = ", ".join(str(r.get("rule_name")) for r in denied)
                detail = f"denylist ({deny_names})"
            parts.append(f"{_KIND_LABELS[kind]}: {detail}")
        posture.update("Effective posture — " + " · ".join(parts))

    @staticmethod
    def _format_rule_chip(rule: dict[str, Any]) -> str:
        name = str(rule.get("rule_name") or "")
        notes: list[str] = []
        if rule.get("require_confirmation"):
            notes.append("confirm")
        if rule.get("max_calls_per_turn") is not None:
            notes.append(f"cap {rule['max_calls_per_turn']}")
        return f"{name} [{', '.join(notes)}]" if notes else name

    def _validate_form(self) -> dict[str, Any] | None:
        kind = self._current_kind()
        name = self.query_one("#personas-policy-name", Input).value.strip()
        if kind not in _VALID_KINDS:
            self._set_status(f"Invalid kind {kind!r}: must be mcp_tool or skill.")
            return None
        if not name:
            self._set_status("Rule name is required.")
            return None
        caps_raw = self.query_one("#personas-policy-caps", Input).value.strip()
        caps: int | None = None
        if caps_raw:
            try:
                caps = int(caps_raw)
            except ValueError:
                caps = -1
            if caps < 1:
                self._set_status("Max calls/turn must be an integer ≥ 1 or blank.")
                return None
        return {
            "rule_kind": kind,
            "rule_name": name,
            "allowed": self.query_one("#personas-policy-allowed", Checkbox).value,
            "require_confirmation": self.query_one(
                "#personas-policy-confirm", Checkbox
            ).value,
            "max_calls_per_turn": caps,
        }

    # -- events --------------------------------------------------------------

    @on(Checkbox.Changed, "#personas-policy-allowed")
    @on(Select.Changed, "#personas-policy-kind")
    def _form_mode_changed(self) -> None:
        self._sync_warning()

    @on(ListView.Selected, "#personas-policy-rules-list")
    def _rule_selected(self, event: ListView.Selected) -> None:
        try:
            index = event.list_view.children.index(event.item)
        except ValueError:
            return
        if not 0 <= index < len(self._rules):
            return
        self._selected_index = index
        rule = self._rules[index]
        kind = str(rule.get("rule_kind") or _DEFAULT_KIND)
        self.query_one("#personas-policy-kind", Select).value = (
            kind if kind in _VALID_KINDS else _DEFAULT_KIND
        )
        self.query_one("#personas-policy-name", Input).value = str(
            rule.get("rule_name") or ""
        )
        self.query_one("#personas-policy-allowed", Checkbox).value = bool(
            rule.get("allowed", True)
        )
        self.query_one("#personas-policy-confirm", Checkbox).value = bool(
            rule.get("require_confirmation")
        )
        caps = rule.get("max_calls_per_turn")
        self.query_one("#personas-policy-caps", Input).value = (
            "" if caps is None else str(caps)
        )
        self._sync_warning()
        self._set_status(f"Editing rule {rule.get('rule_name')!r}.")

    @on(Button.Pressed, "#personas-policy-new")
    def _new_pressed(self) -> None:
        self._selected_index = None
        self._clear_form()
        self._sync_warning()
        self._set_status("")

    @on(Button.Pressed, "#personas-policy-save")
    def _save_pressed(self) -> None:
        rule = self._validate_form()
        if rule is None:
            return
        if self._selected_index is not None and 0 <= self._selected_index < len(
            self._rules
        ):
            self._rules[self._selected_index] = rule
        else:
            self._rules.append(rule)
            self._selected_index = len(self._rules) - 1
        self._reload_list()
        self._sync_warning()
        self._sync_posture_preview()
        self._set_status(
            f"Saved rule {rule['rule_name']!r} (persisted immediately)."
        )
        self.post_message(PersonaPolicyRulesChanged(list(self._rules)))

    @on(Button.Pressed, "#personas-policy-delete")
    def _delete_pressed(self) -> None:
        if self._selected_index is None or not 0 <= self._selected_index < len(
            self._rules
        ):
            self._set_status("Select a rule to delete.")
            return
        removed = self._rules.pop(self._selected_index)
        self._selected_index = None
        self._reload_list()
        self._clear_form()
        self._sync_warning()
        self._sync_posture_preview()
        self._set_status(
            f"Deleted rule {removed.get('rule_name')!r} (persisted immediately)."
        )
        self.post_message(PersonaPolicyRulesChanged(list(self._rules)))
