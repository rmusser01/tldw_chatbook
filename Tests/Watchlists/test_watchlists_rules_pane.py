"""Tests for the Watchlists alert rules pane."""

import time

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Button, DataTable, Input, Select, Static, Switch

from tldw_chatbook.UI.Watchlists_Modules.rules_pane import (
    RefreshRulesRequested,
    RuleFormVisibilityChanged,
    RuleSelected,
    RulesPane,
    SaveRuleRequested,
)


async def _until(pilot, predicate, what: str, *, timeout: float = 20.0) -> None:
    """Pause until ``predicate()`` holds, or fail naming ``what``.

    A press reaches the pane a message hop later and the form mounts on a
    recompose after that, so one pause is not enough under load (TASK-45545).
    """
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError(f"timed out waiting for {what}")
        await pilot.pause(0.02)


async def _until_form(pilot, pane) -> None:
    """Wait for the rule form New opens, with both Selects mounted.

    A Select is in the DOM before its own children are, and setting its value
    then raised `NoMatches` on its label (TASK-46080).
    """

    def selects_mounted() -> bool:
        return all(
            (found := pane.query(selector)) and found.first().is_mounted
            for selector in ("#rules-create-condition", "#rules-create-severity")
        )

    await _until(pilot, selects_mounted, "the rule form")


class RulesPaneHarness(App):
    def __init__(self):
        super().__init__()
        self.captured_messages = []

    def compose(self) -> ComposeResult:
        yield RulesPane()

    def on_rule_selected(self, message: RuleSelected) -> None:
        self.captured_messages.append(("rule_selected", message.rule))

    def on_refresh_rules_requested(self, message: RefreshRulesRequested) -> None:
        self.captured_messages.append(("refresh_rules_requested", None))

    def on_save_rule_requested(self, message: SaveRuleRequested) -> None:
        self.captured_messages.append(("save_rule_requested", message.payload))

    def on_rule_form_visibility_changed(
        self, message: RuleFormVisibilityChanged
    ) -> None:
        self.captured_messages.append(
            ("rule_form_visibility_changed", message.is_open, message.editing_rule)
        )


@pytest.fixture
def sample_rules():
    return [
        {
            "id": "local:watchlist_alert_rule:1",
            "rule_id": 1,
            "name": "No items alert",
            "condition_type": "no_items",
            "severity": "warning",
            "enabled": True,
        },
        {
            "id": "local:watchlist_alert_rule:2",
            "rule_id": 2,
            "name": "Run failed alert",
            "condition_type": "run_failed",
            "severity": "critical",
            "enabled": False,
        },
    ]


@pytest.mark.asyncio
async def test_rules_pane_renders_table_and_toolbar():
    app = RulesPaneHarness()
    async with app.run_test(size=(120, 40)):
        pane = app.query_one(RulesPane)
        assert pane.query_one("#rules-refresh-button", Button)
        assert pane.query_one("#rules-new-button", Button)
        assert pane.query_one("#rules-table", DataTable)


@pytest.mark.asyncio
async def test_rules_pane_carries_one_line_of_guidance_when_empty():
    """TASK-2313, AC#4: matching Runs/Notifications' identical fix."""
    app = RulesPaneHarness()
    async with app.run_test(size=(120, 40)):
        pane = app.query_one(RulesPane)
        assert pane.rules == [], "precondition: nothing seeded"
        hint = pane.query_one("#rules-empty-state", Static)
        assert "No alert rules yet" in str(hint.renderable)


@pytest.mark.asyncio
async def test_rules_pane_hides_the_guidance_once_rows_exist(sample_rules):
    app = RulesPaneHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        pane = app.query_one(RulesPane)
        pane.rules = sample_rules
        await pilot.pause()
        assert not pane.query("#rules-empty-state")


@pytest.mark.asyncio
async def test_rules_pane_populates_table(sample_rules):
    app = RulesPaneHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        pane = app.query_one(RulesPane)
        pane.rules = sample_rules
        await pilot.pause()

        table = pane.query_one("#rules-table", DataTable)
        assert table.row_count == 2


@pytest.mark.asyncio
async def test_rules_pane_refresh_posts_request():
    app = RulesPaneHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        pane = app.query_one(RulesPane)
        pane.query_one("#rules-refresh-button", Button).press()
        await _until(pilot, lambda: app.captured_messages, "the refresh request")

        assert app.captured_messages == [("refresh_rules_requested", None)]


@pytest.mark.asyncio
async def test_rules_pane_selects_rule_and_posts_message(sample_rules):
    app = RulesPaneHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        pane = app.query_one(RulesPane)
        pane.rules = sample_rules
        await pilot.pause()

        pane.select_rule_by_id("local:watchlist_alert_rule:1")
        await pilot.pause()

        assert pane.selected_rule == sample_rules[0]
        assert app.captured_messages == [("rule_selected", sample_rules[0])]


@pytest.mark.asyncio
async def test_rules_pane_new_rule_form_posts_request():
    app = RulesPaneHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        pane = app.query_one(RulesPane)
        pane.query_one("#rules-new-button", Button).press()
        await _until_form(pilot, pane)

        assert pane.query_one("#rules-create-form")
        pane.query_one("#rules-create-name", Input).value = "High error rate"
        pane.query_one("#rules-create-condition", Select).value = "error_rate_above"
        pane.query_one("#rules-create-threshold", Input).value = "0.5"
        pane.query_one("#rules-create-severity", Select).value = "critical"
        pane.query_one("#rules-create-enabled", Switch).value = True
        pane.query_one("#rules-create-submit", Button).press()
        await _until(
            pilot,
            lambda: not pane.query("#rules-create-form")
            and any(m[0] == "save_rule_requested" for m in app.captured_messages),
            "the submit to close the form",
        )

        assert not pane.query("#rules-create-form")
        # Fix round 2, Finding 4: the pane now also posts
        # RuleFormVisibilityChanged when the form opens (New Rule button) and
        # closes (Submit) -- legitimate additional messages, not a regression
        # -- so this filters for the save request specifically rather than
        # asserting the total message count.
        save_requests = [
            message
            for message in app.captured_messages
            if message[0] == "save_rule_requested"
        ]
        assert len(save_requests) == 1
        kind, payload = save_requests[0]
        assert kind == "save_rule_requested"
        assert payload["name"] == "High error rate"
        assert payload["condition_type"] == "error_rate_above"
        assert payload["condition_value"] == {"threshold": 0.5}
        assert payload["severity"] == "critical"
        assert payload["enabled"] is True


@pytest.mark.asyncio
async def test_condition_and_severity_selects_each_carry_a_visible_label():
    """TASK-2310: both Selects in the rule form were unlabeled -- a
    `Static` label must sit immediately before each."""
    app = RulesPaneHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        pane = app.query_one(RulesPane)
        pane.query_one("#rules-new-button", Button).press()
        await _until_form(pilot, pane)

        form = pane.query_one("#rules-create-form")
        children = list(form.children)
        ids = [child.id for child in children]

        def label_immediately_before(select_id: str, expected_text: str) -> None:
            index = next(i for i, cid in enumerate(ids) if cid == select_id)
            label = children[index - 1]
            assert isinstance(label, Static), (
                f"expected a Static label immediately before #{select_id}, "
                f"DOM order was: {ids}"
            )
            assert str(label.renderable) == expected_text

        label_immediately_before("rules-create-condition", "Condition")
        label_immediately_before("rules-create-severity", "Severity")


@pytest.mark.asyncio
async def test_threshold_field_explains_its_unit_and_updates_with_condition():
    """TASK-2310: Threshold had a bare "Threshold" placeholder and no unit
    anywhere -- and its actual meaning (a 0-1 fraction for error rate, a
    plain item count for items below/above, unused for no_items/run_failed)
    depends entirely on the selected Condition. The placeholder and help
    line must both track a live Condition change, in place (the form must
    not recompose mid-edit -- that would discard whatever the user already
    typed into Name)."""
    app = RulesPaneHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        pane = app.query_one(RulesPane)
        pane.query_one("#rules-new-button", Button).press()
        await _until_form(pilot, pane)

        name_input = pane.query_one("#rules-create-name", Input)
        name_input.value = "In-progress edit"
        threshold_input = pane.query_one("#rules-create-threshold", Input)
        threshold_help = pane.query_one("#rules-create-threshold-help", Static)

        # Default (no_items): not used.
        assert threshold_input.placeholder == "Not used"
        assert "zero items" in str(threshold_help.renderable)

        condition_select = pane.query_one("#rules-create-condition", Select)
        condition_select.value = "error_rate_above"
        await pilot.pause()
        assert threshold_input.placeholder == "0.5 = 50%"
        assert "50%" in str(threshold_help.renderable)

        condition_select.value = "items_below"
        await pilot.pause()
        assert threshold_input.placeholder == "e.g. 5"
        assert "item count" in str(threshold_help.renderable).lower()

        # The in-progress edit must have survived every condition change --
        # this is proof the update was in-place, not a recompose.
        assert pane.query_one("#rules-create-name", Input).value == "In-progress edit"


# --- Fix round 2, Finding 4: `RuleFormVisibilityChanged` lets the owning
# screen mirror the edit-form state so an in-progress edit survives an
# unrelated workbench rebuild, the same treatment
# CreateFormVisibilityChanged already gives the Sources create form. These
# pin the message's payload shape; the end-to-end "survives a rail toggle"
# behavior is covered at the screen level in
# Tests/UI/test_watchlists_destination_shell.py.


@pytest.mark.asyncio
async def test_rules_pane_edit_rule_posts_form_visibility_with_the_rule(sample_rules):
    app = RulesPaneHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        pane = app.query_one(RulesPane)
        pane.rules = sample_rules
        await pilot.pause()

        pane.edit_rule(sample_rules[1])
        await _until(
            pilot,
            lambda: ("rule_form_visibility_changed", True, sample_rules[1])
            in app.captured_messages,
            "the form-opened message",
        )

        assert (
            "rule_form_visibility_changed",
            True,
            sample_rules[1],
        ) in app.captured_messages


@pytest.mark.asyncio
async def test_rules_pane_new_rule_button_posts_form_visibility_without_a_rule():
    app = RulesPaneHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        pane = app.query_one(RulesPane)
        pane.query_one("#rules-new-button", Button).press()
        await _until(
            pilot,
            lambda: ("rule_form_visibility_changed", True, None)
            in app.captured_messages,
            "the form-opened message",
        )

        assert ("rule_form_visibility_changed", True, None) in app.captured_messages


@pytest.mark.asyncio
async def test_rules_pane_cancel_posts_form_closed(sample_rules):
    app = RulesPaneHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        pane = app.query_one(RulesPane)
        pane.rules = sample_rules
        await pilot.pause()

        pane.edit_rule(sample_rules[0])
        await _until(pilot, lambda: pane.query("#rules-create-cancel"), "the rule form")
        pane.query_one("#rules-create-cancel", Button).press()
        await _until(
            pilot,
            lambda: [
                m[1]
                for m in app.captured_messages
                if m[0] == "rule_form_visibility_changed"
            ][-1:]
            == [False],
            "the form-closed message",
        )

        visibility_events = [
            message
            for message in app.captured_messages
            if message[0] == "rule_form_visibility_changed"
        ]
        assert visibility_events[-1][1] is False, (
            "Cancel should post a form-closed event as the LAST visibility change"
        )
