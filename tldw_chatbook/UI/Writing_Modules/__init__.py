"""Writing Suite UI controller modules, resolved lazily."""

from importlib import import_module

_EXPORTS = {
    "DEFAULT_MAX_SCENE_CHARS": "writing_assistant_controller",
    "GatewayWritingAssistantBackend": "writing_assistant_controller",
    "NARROW_WORKBENCH_WIDTH": "writing_session_state",
    "ProseMeasure": "writing_session_state",
    "WritingAssistantBackend": "writing_assistant_controller",
    "WritingAssistantCapabilities": "writing_assistant_controller",
    "WritingAssistantController": "writing_assistant_controller",
    "WritingAssistantRequest": "writing_assistant_controller",
    "WritingChatTurn": "writing_assistant_controller",
    "WritingController": "writing_controller",
    "WritingMode": "writing_session_state",
    "WritingSceneContext": "writing_assistant_controller",
    "WritingSessionState": "writing_session_state",
    "build_writing_assistant_messages": "writing_assistant_controller",
    "count_words": "writing_session_state",
    "truncate_scene_window": "writing_assistant_controller",
}

__all__ = [
    "DEFAULT_MAX_SCENE_CHARS",
    "GatewayWritingAssistantBackend",
    "NARROW_WORKBENCH_WIDTH",
    "ProseMeasure",
    "WritingAssistantBackend",
    "WritingAssistantCapabilities",
    "WritingAssistantController",
    "WritingAssistantRequest",
    "WritingChatTurn",
    "WritingController",
    "WritingMode",
    "WritingSceneContext",
    "WritingSessionState",
    "build_writing_assistant_messages",
    "count_words",
    "truncate_scene_window",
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
