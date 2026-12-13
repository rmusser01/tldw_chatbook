"""External-folder tools stay off in a served child (TASK-46540 review).

TASK-46540 rewrote the served-mode check in ``compose_external_files`` (and in
the folder-access review) from a by-name ``getattr`` to
``app_services.read_served_relay_publisher``. These tests pin the accessor's
four cases and the advertise decision it drives, so a broken accessor (one
that always answers None) can no longer advertise local folder tools from a
served child with every test green.
"""

from types import SimpleNamespace

import pytest

from tldw_chatbook.Agents.execution_capacity import WorkOrigin
from tldw_chatbook.Chat import console_external_file_search as external
from tldw_chatbook.app_services import read_served_relay_publisher

_PUBLISHER = object()


class _NoRelayAttribute:
    """A test double that predates the attribute."""


@pytest.mark.parametrize(
    ("app", "expected"),
    [
        pytest.param(None, None, id="no-app"),
        pytest.param(_NoRelayAttribute(), None, id="double-without-attribute"),
        pytest.param(SimpleNamespace(served_relay_publisher=None), None, id="native-app"),
        pytest.param(
            SimpleNamespace(served_relay_publisher=_PUBLISHER), _PUBLISHER, id="served-child"
        ),
    ],
)
def test_read_served_relay_publisher_answers_each_app_shape(app, expected) -> None:
    assert read_served_relay_publisher(app) is expected


def _tree(publisher):
    app = SimpleNamespace(
        served_relay_publisher=publisher,
        workspace_registry_service=object(),
    )
    return SimpleNamespace(
        origin=WorkOrigin.MANUAL,
        light_surface=False,
        workspace="ws-project",
        session=SimpleNamespace(runtime_backend="local"),
        app=app,
    )


@pytest.fixture
def advertise(monkeypatch):
    """compose_external_files with the config gate on and a recording class."""
    built = []

    class _Recorded:
        def __init__(self, tree, registry, service, persona_verdict) -> None:
            built.append((tree, registry))

    monkeypatch.setattr(external, "_enabled", lambda: True)
    monkeypatch.setattr(external, "ConsoleExternalFiles", _Recorded)
    return built


def test_a_served_child_never_advertises_external_folder_tools(advertise) -> None:
    tree = _tree(_PUBLISHER)

    assert external.compose_external_files(tree, object(), None) is None
    assert advertise == []


def test_a_native_app_advertises_from_a_primary_local_workspace_turn(advertise) -> None:
    tree = _tree(None)

    assert external.compose_external_files(tree, object(), None) is not None
    assert advertise == [(tree, tree.app.workspace_registry_service)]
