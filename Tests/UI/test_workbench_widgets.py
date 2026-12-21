from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from textual.widgets import Button

from tldw_chatbook.UI.Workbench.workbench_state import (
    RecoveryState,
    WorkbenchAction,
    WorkbenchHeaderState,
    WorkbenchMode,
    WorkbenchState,
)
from tldw_chatbook.UI.Workbench.workbench_widgets import (
    CommandStrip,
    DestinationHeader,
    ModeStrip,
    RecoveryCallout,
    WorkbenchActionRequested,
    WorkbenchFrame,
    _schedule_sort_state_children,
    _sort_state_children,
    _UNSYNCED,
)


def _state(
    *,
    subtitle: str = "",
    action_label: str = "Settings",
    recovery_body: str = "Choose a provider to continue.",
) -> WorkbenchState:
    return WorkbenchState(
        header=WorkbenchHeaderState(
            title="Console",
            subtitle=subtitle,
            status="ready",
        ),
        modes=(
            WorkbenchMode(id="chat", label="Chat", active=True, status="ready"),
            WorkbenchMode(id="rag", label="RAG", status="empty"),
        ),
        actions=(
            WorkbenchAction(
                id="provider-recovery",
                label=action_label,
                tooltip="Open provider settings",
                primary=True,
            ),
        ),
        recovery=RecoveryState(
            title="Provider required",
            body=recovery_body,
            action=WorkbenchAction(
                id="provider-recovery",
                label=action_label,
                tooltip="Open provider settings",
                primary=True,
            ),
        ),
        route_id="console",
    )


def test_workbench_frame_sync_state_dispatches_one_snapshot_to_every_region():
    state = _state(
        subtitle="Provider setup needed",
        action_label="Choose model",
        recovery_body="Choose a model before running Search/RAG.",
    )
    collaborators = {
        "#workbench-header": SimpleNamespace(sync_state=Mock()),
        "#workbench-mode-strip": SimpleNamespace(sync_modes=Mock()),
        "#workbench-command-strip": SimpleNamespace(sync_actions=Mock()),
        "#workbench-recovery": SimpleNamespace(sync_state=Mock()),
        "#workbench-state-block": SimpleNamespace(sync_state=Mock()),
    }
    frame = SimpleNamespace(
        state=None,
        query_one=Mock(side_effect=lambda selector, *_args: collaborators[selector]),
        _sync_panes=Mock(),
        set_class=Mock(),
        add_class=Mock(),
        remove_class=Mock(),
        # TASK-36571: density and status classes swap in one call each; the
        # status swap restyles the frame node alone.
        update_classes=Mock(),
        has_class=Mock(return_value=False),
        app=SimpleNamespace(stylesheet=SimpleNamespace(update_nodes=Mock())),
        _route_class=None,
    )

    WorkbenchFrame.sync_state(frame, state)

    collaborators["#workbench-header"].sync_state.assert_called_once_with(state.header)
    collaborators["#workbench-mode-strip"].sync_modes.assert_called_once_with(
        state.modes
    )
    collaborators["#workbench-command-strip"].sync_actions.assert_called_once_with(
        state.actions
    )
    collaborators["#workbench-recovery"].sync_state.assert_called_once_with(
        state.recovery
    )
    collaborators["#workbench-state-block"].sync_state.assert_called_once_with(state)
    frame._sync_panes.assert_called_once_with(state.panes)
    frame.add_class.assert_called_once_with("route-console")
    assert frame._route_class == "route-console"


def test_recovery_action_posts_typed_workbench_request():
    strip = SimpleNamespace(post_message=Mock())
    button = SimpleNamespace(_workbench_action_id="provider-recovery")
    event = SimpleNamespace(button=button, stop=Mock())

    CommandStrip.on_workbench_button_pressed(strip, event)

    event.stop.assert_called_once_with()
    posted = strip.post_message.call_args.args[0]
    assert isinstance(posted, WorkbenchActionRequested)
    assert posted.action_id == "provider-recovery"


@pytest.mark.parametrize(
    ("attribute_name", "initial_ids", "desired_ids"),
    [
        ("_workbench_action_id", ["settings", "send"], ["send", "settings"]),
        ("_workbench_mode_id", ["chat", "rag"], ["rag", "chat"]),
        ("_workbench_pane_id", ["context", "transcript"], ["transcript", "context"]),
    ],
)
def test_state_child_sorting_matches_latest_snapshot(
    attribute_name,
    initial_ids,
    desired_ids,
):
    children = [
        SimpleNamespace(**{attribute_name: child_id}) for child_id in initial_ids
    ]
    widget = SimpleNamespace(children=children)

    def sort_children(*, key):
        widget.children.sort(key=key)

    widget.sort_children = sort_children

    _sort_state_children(
        widget,
        {child_id: index for index, child_id in enumerate(desired_ids)},
        attribute_name,
    )

    assert [getattr(child, attribute_name) for child in widget.children] == desired_ids


# ---------------------------------------------------------------------------
# task-15452: sorting and pushing are both skipped when nothing moved
# ---------------------------------------------------------------------------


def _ordered_children(attribute_name, ids):
    return [SimpleNamespace(**{attribute_name: child_id}) for child_id in ids]


def test_state_child_sorting_is_skipped_when_the_order_already_matches():
    """`sort_children` is never free: it bumps the DOM version regardless.

    `NodeList._sort` calls `NodeList.updated`, which increments the update
    counter on this widget AND every ancestor up to the screen -- and that
    counter is part of the `query_one` LRU cache key. A no-op sort therefore
    evicts every cached `#id` lookup on the screen for nothing.
    """
    widget = SimpleNamespace(
        children=_ordered_children("_workbench_action_id", ["send", "settings"]),
        sort_children=Mock(),
    )

    _sort_state_children(
        widget,
        {"send": 0, "settings": 1},
        "_workbench_action_id",
    )

    widget.sort_children.assert_not_called()


def test_scheduling_a_state_child_sort_is_skipped_when_the_order_matches():
    """Not even the `call_next` message is worth posting for a no-op sort."""
    widget = SimpleNamespace(
        children=_ordered_children("_workbench_mode_id", ["chat", "rag"]),
        call_next=Mock(),
    )

    _schedule_sort_state_children(
        widget,
        {"chat": 0, "rag": 1},
        "_workbench_mode_id",
    )

    widget.call_next.assert_not_called()


def test_scheduling_a_state_child_sort_still_happens_when_the_order_differs():
    widget = SimpleNamespace(
        children=_ordered_children("_workbench_mode_id", ["rag", "chat"]),
        call_next=Mock(),
    )

    _schedule_sort_state_children(
        widget,
        {"chat": 0, "rag": 1},
        "_workbench_mode_id",
    )

    widget.call_next.assert_called_once()


def test_a_child_queued_for_removal_never_hides_a_real_reorder():
    """Children pending removal are still in `children` at schedule time.

    They key to `len(desired_order)` -- so they can only ever ADD an
    inversion, never mask one, and the conservative verdict is a schedule.
    """
    widget = SimpleNamespace(
        children=_ordered_children(
            "_workbench_action_id", ["stale", "settings", "send"]
        ),
        call_next=Mock(),
    )

    _schedule_sort_state_children(
        widget,
        {"send": 0, "settings": 1},
        "_workbench_action_id",
    )

    widget.call_next.assert_called_once()


def test_destination_header_skips_a_state_it_has_already_pushed():
    state = WorkbenchHeaderState(title="Console", subtitle="Ready", status="ready")
    header = SimpleNamespace(
        state=None,
        _synced_state=state,
        query_one=Mock(),
        set_class=Mock(),
    )

    DestinationHeader.sync_state(header, state)

    header.query_one.assert_not_called()
    header.set_class.assert_not_called()
    # `self.state` is still adopted, so identity semantics are unchanged.
    assert header.state is state


def test_destination_header_first_sync_runs_even_for_the_constructor_state():
    """The `on_mount` trap: `self.state` already equals the synced state.

    Comparing against `self.state` instead of a dedicated sentinel would
    turn every widget's mount-time self-sync into a no-op and leave the
    status/density classes -- which `compose` never sets -- unapplied.
    """
    state = WorkbenchHeaderState(title="Console", subtitle="Ready", status="running")
    header = SimpleNamespace(
        state=state,
        _synced_state=_UNSYNCED,
        query_one=Mock(return_value=Mock()),
        set_class=Mock(),
        # TASK-36571: the status classes swap in one call and restyle the
        # header node alone; density classes swap in one call too.
        has_class=Mock(return_value=False),
        update_classes=Mock(),
        app=SimpleNamespace(stylesheet=SimpleNamespace(update_nodes=Mock())),
    )

    DestinationHeader.sync_state(header, state)

    assert header.query_one.call_count == 3
    assert header.set_class.call_count > 0
    applied = [call.args[0] for call in header.update_classes.call_args_list]
    assert any(classes.get("status-running") for classes in applied)
    assert any(classes.get("density-normal") for classes in applied)
    header.app.stylesheet.update_nodes.assert_called_once_with([header], animate=True)
    assert header._synced_state == state


def test_mode_strip_skips_modes_it_has_already_pushed():
    modes = (WorkbenchMode(id="chat", label="Chat", active=True),)
    strip = SimpleNamespace(
        modes=(),
        _synced_modes=modes,
        children=[],
        mount=Mock(),
        call_next=Mock(),
    )

    ModeStrip.sync_modes(strip, modes)

    strip.mount.assert_not_called()
    strip.call_next.assert_not_called()
    assert strip.modes == modes


def test_command_strip_skips_actions_it_has_already_pushed():
    actions = (WorkbenchAction(id="send", label="Send", disabled=True),)
    strip = SimpleNamespace(
        actions=(),
        _synced_actions=actions,
        children=[],
        mount=Mock(),
        call_next=Mock(),
        _button_ids_by_action_id={"send": "workbench-action-send"},
    )

    CommandStrip.sync_actions(strip, actions)

    strip.mount.assert_not_called()
    strip.call_next.assert_not_called()
    assert strip.actions == actions
    assert strip._button_ids_by_action_id == {"send": "workbench-action-send"}


def test_command_strip_still_pushes_a_changed_action():
    """A one-attribute change (Send flipping enabled) must still land."""
    synced = (WorkbenchAction(id="send", label="Send", disabled=True),)
    changed = (WorkbenchAction(id="send", label="Send", disabled=False, primary=True),)
    button = Button("Send", id="workbench-action-send")
    setattr(button, "_workbench_action_id", "send")
    strip = SimpleNamespace(
        actions=synced,
        _synced_actions=synced,
        children=[button],
        mount=Mock(),
        call_next=Mock(),
        _button_ids_by_action_id={},
        _button_id=CommandStrip._button_id,
        _sync_button=Mock(),
    )

    CommandStrip.sync_actions(strip, changed)

    strip._sync_button.assert_called_once_with(button, changed[0])
    assert strip._synced_actions == changed


def test_recovery_callout_skips_a_state_it_has_already_pushed():
    state = RecoveryState(title="Provider required", body="Choose a provider.")
    callout = SimpleNamespace(
        state=None,
        _synced_state=state,
        query_one=Mock(),
        set_class=Mock(),
    )

    RecoveryCallout.sync_state(callout, state)

    callout.query_one.assert_not_called()
    callout.set_class.assert_not_called()
    assert callout.state is state


def test_recovery_callout_first_sync_of_none_still_hides_the_callout():
    """`None` is a real recovery state, hence the dedicated sentinel."""
    callout = SimpleNamespace(
        state=None,
        _synced_state=_UNSYNCED,
        _plain_text="stale",
        display=True,
        query_one=Mock(return_value=Mock()),
        set_class=Mock(),
    )

    RecoveryCallout.sync_state(callout, None)

    assert callout.display is False
    assert callout._plain_text == ""
    callout.set_class.assert_any_call(True, "is-hidden")
    assert callout._synced_state is None


def test_workbench_frame_direct_child_ids_are_stable_data_contract():
    frame = SimpleNamespace(
        children=[
            SimpleNamespace(id="workbench-header"),
            SimpleNamespace(id="workbench-mode-strip"),
            SimpleNamespace(id="workbench-command-strip"),
        ]
    )

    assert WorkbenchFrame.get_direct_child_ids(frame) == (
        "workbench-header",
        "workbench-mode-strip",
        "workbench-command-strip",
    )


@pytest.mark.asyncio
async def test_mode_strip_rewrites_only_a_chip_whose_label_changed(monkeypatch):
    """TASK-40608: a status or active change re-set every chip's label.

    ``Static.update`` asks for a whole-screen layout even for the copy a chip
    already shows. Classes still follow every change; only new copy is written.
    """
    from textual.app import App
    from textual.widgets import Static

    modes = (
        WorkbenchMode(id="chat", label="Chat", active=True, status="ready"),
        WorkbenchMode(id="rag", label="RAG", status="empty"),
    )
    strip = ModeStrip(modes, id="strip")

    class Host(App):
        def compose(self):
            yield strip

    async with Host().run_test() as pilot:
        await pilot.pause()
        chat, rag = strip.query_one("#workbench-mode-chat"), strip.query_one("#workbench-mode-rag")
        updated: list[Static] = []
        update = Static.update

        def recorded(widget, *args, **kwargs):
            updated.append(widget)
            return update(widget, *args, **kwargs)

        monkeypatch.setattr(Static, "update", recorded)

        strip.sync_modes(
            (
                WorkbenchMode(id="chat", label="Chat", status="ready"),
                WorkbenchMode(id="rag", label="RAG", active=True, status="running"),
            )
        )
        assert updated == []
        assert not chat.has_class("is-active")
        assert rag.has_class("is-active") and rag.has_class("status-running")

        strip.sync_modes(
            (
                WorkbenchMode(id="chat", label="Chat", status="ready"),
                WorkbenchMode(id="rag", label="RAG (2)", active=True, status="running"),
            )
        )
        assert updated == [rag]
        assert rag.content == "RAG (2)"


@pytest.mark.asyncio
async def test_strips_mount_nothing_once_the_app_is_exiting():
    """TASK-48180: a Console sync worker still running at shutdown ended a
    run on ``MountError: Can't mount widget(s) before ModeStrip(...) is
    mounted``. Once ``App._exit`` is set Textual reports every node as
    detached and ``mount`` raises. A mode strip, a command strip or a
    frame's pane region handed a snapshot that drops one child and adds
    another must then change nothing: no removal, no mount, no id-map write,
    and nothing recorded as pushed, so the same snapshot still applies later.
    """
    from dataclasses import replace

    from textual.app import App

    from tldw_chatbook.UI.Workbench.workbench_state import WorkbenchPaneState

    modes = (
        WorkbenchMode(id="chat", label="Chat", active=True),
        WorkbenchMode(id="rag", label="RAG"),
    )
    next_modes = (modes[0], WorkbenchMode(id="sources", label="Sources"))
    actions = (
        WorkbenchAction(id="send", label="Send"),
        WorkbenchAction(id="stop", label="Stop"),
    )
    next_actions = (actions[0], WorkbenchAction(id="retry", label="Retry"))
    panes = (
        WorkbenchPaneState(id="transcript", title="Transcript"),
        WorkbenchPaneState(id="notes", title="Notes"),
    )
    next_panes = (panes[0], WorkbenchPaneState(id="sources", title="Sources"))
    mode_strip = ModeStrip(modes, id="modes")
    command_strip = CommandStrip(actions, id="actions")
    frame = WorkbenchFrame(replace(_state(), panes=panes), id="frame")

    class Host(App):
        def compose(self):
            yield mode_strip
            yield command_strip
            yield frame

    def ids(widget) -> set[str]:
        return {child.id for child in widget.children if not child._pruning}

    app = Host()
    async with app.run_test() as pilot:
        await pilot.pause()
        region = frame.query_one("#workbench-pane-region")
        # The first sync of each strip records its state, as a live app does.
        mode_strip.sync_modes(modes)
        command_strip.sync_actions(actions)
        await pilot.pause()
        button_ids = dict(command_strip._button_ids_by_action_id)
        app._exit = True
        try:
            mode_strip.sync_modes(next_modes)
            command_strip.sync_actions(next_actions)
            frame._sync_panes(next_panes)
        finally:
            app._exit = False
        for container in (mode_strip, command_strip, region):
            assert not any(child._pruning for child in container.children)
        assert ids(mode_strip) == {"workbench-mode-chat", "workbench-mode-rag"}
        assert ids(command_strip) == {"workbench-action-send", "workbench-action-stop"}
        assert ids(region) == {"workbench-pane-transcript", "workbench-pane-notes"}
        assert command_strip._button_ids_by_action_id == button_ids
        assert mode_strip._synced_modes == modes
        assert command_strip._synced_actions == actions

        # Nothing was recorded as pushed, so the same snapshots still apply.
        mode_strip.sync_modes(next_modes)
        command_strip.sync_actions(next_actions)
        frame._sync_panes(next_panes)
        await pilot.pause()
        assert ids(mode_strip) == {"workbench-mode-chat", "workbench-mode-sources"}
        assert ids(command_strip) == {
            "workbench-action-send",
            "workbench-action-retry",
        }
        assert ids(region) == {
            "workbench-pane-transcript",
            "workbench-pane-sources",
        }
