"""Writing Suite widgets, resolved lazily for lightweight pre-import."""

from importlib import import_module

_EXPORTS = {
    "WritingAgentPanel": "writing_agent_panel",
    "WritingLeaderPopup": "writing_leader_popup",
    "WritingMetadataModal": "writing_modals",
    "WritingNameInputModal": "writing_modals",
    "WritingOutlineRail": "writing_outline_rail",
    "WritingProseEditor": "writing_prose_editor",
    "WritingQuickJumpModal": "writing_modals",
    "WritingTrashModal": "writing_modals",
    "WritingVersionsModal": "writing_modals",
}

__all__ = [
    "WritingAgentPanel",
    "WritingLeaderPopup",
    "WritingMetadataModal",
    "WritingNameInputModal",
    "WritingOutlineRail",
    "WritingProseEditor",
    "WritingQuickJumpModal",
    "WritingTrashModal",
    "WritingVersionsModal",
]


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module("." + module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
