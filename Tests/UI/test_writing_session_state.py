"""Unit tests for pure WritingSessionState module."""

from __future__ import annotations

import pytest

from tldw_chatbook.UI.Writing_Modules.writing_session_state import (
    NARROW_WORKBENCH_WIDTH,
    WritingSessionState,
    count_words,
)


def test_state_round_trip_and_toggles() -> None:
    state = WritingSessionState()
    assert state.landing_mode(has_restorable_scene=True) == "quiet"
    assert state.landing_mode(has_restorable_scene=False) == "workbench"

    assert state.toggle_mode() == "workbench"
    assert state.cycle_measure() == "wide"
    assert state.cycle_measure() == "full"
    assert state.cycle_measure() == "focused"
    assert state.toggle_mode() == "quiet"
    assert state.toggle_mode() == "workbench"

    state.source = "server"
    state.project_id = "p1"
    state.scene_id = "s1"
    state.prose_measure = "wide"
    state.outline_visible = False
    state.agent_visible = True
    state.explicit_rail_override = True

    restored = WritingSessionState()
    restored.restore_from_dict(state.to_dict())
    assert restored.source == "server"
    assert restored.project_id == "p1"
    assert restored.scene_id == "s1"
    assert restored.mode == "workbench"
    assert restored.prose_measure == "wide"
    assert restored.outline_visible is False
    assert restored.agent_visible is True
    assert restored.explicit_rail_override is True


def test_narrow_terminal_auto_collapses_unless_explicitly_overridden() -> None:
    state = WritingSessionState(mode="workbench", outline_visible=True, agent_visible=True)
    assert state.effective_rails(terminal_width=120) == (True, True)
    assert state.effective_rails(terminal_width=NARROW_WORKBENCH_WIDTH) == (True, True)
    assert state.effective_rails(terminal_width=88) == (False, False)
    state.explicit_rail_override = True
    assert state.effective_rails(terminal_width=88) == (True, True)


def test_quiet_mode_always_hides_rails() -> None:
    state = WritingSessionState(
        mode="quiet",
        outline_visible=True,
        agent_visible=True,
        explicit_rail_override=True,
    )
    assert state.effective_rails(terminal_width=160) == (False, False)
    assert state.effective_rails(terminal_width=80) == (False, False)


def test_state_validation_rejects_invalid_enum_values() -> None:
    with pytest.raises(ValueError, match="mode"):
        WritingSessionState(mode="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="source"):
        WritingSessionState(source="remote")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="prose_measure"):
        WritingSessionState(prose_measure="narrow")  # type: ignore[arg-type]


def test_restore_from_dict_handles_none_and_invalid_values_gracefully() -> None:
    state = WritingSessionState(source="server", project_id="p1", mode="workbench")
    state.restore_from_dict(None)
    assert state.source == "server"
    assert state.project_id == "p1"
    assert state.mode == "workbench"

    fresh = WritingSessionState()
    fresh.restore_from_dict(
        {
            "mode": "unknown",
            "source": "bogus",
            "prose_measure": "huge",
            "project_id": "",
            "scene_id": None,
            "outline_visible": 0,
            "agent_visible": 1,
        }
    )
    assert fresh.mode == "quiet"
    assert fresh.source == "local"
    assert fresh.prose_measure == "focused"
    assert fresh.project_id is None
    assert fresh.scene_id is None
    assert fresh.outline_visible is False
    assert fresh.agent_visible is True


def test_count_words() -> None:
    assert count_words("") == 0
    assert count_words("   \n\t  ") == 0
    assert count_words("Hello world") == 2
    assert count_words("Line one\n\nLine   two\tthree") == 5


def test_package_exports_writing_session_state_symbols() -> None:
    from tldw_chatbook.UI.Writing_Modules import (
        NARROW_WORKBENCH_WIDTH as exported_width,
        ProseMeasure,
        WritingController,
        WritingMode,
        WritingSessionState as exported_state,
        count_words as exported_count_words,
    )

    assert exported_width == 100
    assert exported_state is WritingSessionState
    assert exported_count_words is count_words
    assert WritingController is not None
    assert WritingMode is not None
    assert ProseMeasure is not None
