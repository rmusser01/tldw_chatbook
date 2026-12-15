"""Writing Suite UI controller modules, resolved lazily."""

from importlib import import_module

_EXPORTS = {
    "CHARACTER_ROLES": "writing_helper_models",
    "DEFAULT_MAX_SCENE_CHARS": "writing_assistant_controller",
    "GatewayWritingAssistantBackend": "writing_assistant_controller",
    "HELPER_KIND_LABELS": "writing_helper_models",
    "MAX_ENTITY_NAME_CHARS": "writing_helper_models",
    "MAX_HELPER_SCENE_CHARS": "writing_helper_models",
    "MAX_HELPER_SELECTION_CHARS": "writing_helper_models",
    "MAX_RESEARCH_EXCERPT_CHARS": "writing_helper_models",
    "MAX_RESEARCH_SOURCES": "writing_helper_models",
    "NARROW_WORKBENCH_WIDTH": "writing_session_state",
    "ProseMeasure": "writing_session_state",
    "RESEARCH_SOURCE_KEYS": "writing_helper_models",
    "ResearchSourceCandidate": "writing_helper_models",
    "ResearchSourceDiagnostic": "writing_helper_models",
    "ResearchSourceKey": "writing_helper_models",
    "SaveJobResult": "writing_helper_runtime",
    "WORLD_INFO_KINDS": "writing_helper_models",
    "WritingAssistantBackend": "writing_assistant_controller",
    "WritingAssistantCapabilities": "writing_assistant_controller",
    "WritingAssistantController": "writing_assistant_controller",
    "WritingAssistantRequest": "writing_assistant_controller",
    "WritingChatTurn": "writing_assistant_controller",
    "WritingController": "writing_controller",
    "WritingHelperCounts": "writing_helper_models",
    "WritingHelperKind": "writing_helper_models",
    "WritingHelperRequest": "writing_helper_models",
    "WritingHelperRuntime": "writing_helper_runtime",
    "WritingHelperStatus": "writing_helper_models",
    "WritingMode": "writing_session_state",
    "WritingSceneContext": "writing_assistant_controller",
    "WritingSessionState": "writing_session_state",
    "build_helper_messages": "writing_helper_models",
    "build_writing_assistant_messages": "writing_assistant_controller",
    "count_words": "writing_session_state",
    "derive_job_title": "writing_helper_models",
    "extract_grounded_citations": "writing_helper_models",
    "extract_json_object": "writing_helper_models",
    "format_helper_copy_text": "writing_helper_models",
    "format_helper_preview_markdown": "writing_helper_models",
    "normalize_character_draft": "writing_helper_models",
    "normalize_world_info_draft": "writing_helper_models",
    "summarize_helper_counts": "writing_helper_models",
    "truncate_scene_window": "writing_assistant_controller",
}

__all__ = [
    "CHARACTER_ROLES",
    "DEFAULT_MAX_SCENE_CHARS",
    "GatewayWritingAssistantBackend",
    "HELPER_KIND_LABELS",
    "MAX_ENTITY_NAME_CHARS",
    "MAX_HELPER_SCENE_CHARS",
    "MAX_HELPER_SELECTION_CHARS",
    "MAX_RESEARCH_EXCERPT_CHARS",
    "MAX_RESEARCH_SOURCES",
    "NARROW_WORKBENCH_WIDTH",
    "ProseMeasure",
    "RESEARCH_SOURCE_KEYS",
    "ResearchSourceCandidate",
    "ResearchSourceDiagnostic",
    "ResearchSourceKey",
    "SaveJobResult",
    "WORLD_INFO_KINDS",
    "WritingAssistantBackend",
    "WritingAssistantCapabilities",
    "WritingAssistantController",
    "WritingAssistantRequest",
    "WritingChatTurn",
    "WritingController",
    "WritingHelperCounts",
    "WritingHelperKind",
    "WritingHelperRequest",
    "WritingHelperRuntime",
    "WritingHelperStatus",
    "WritingMode",
    "WritingSceneContext",
    "WritingSessionState",
    "build_helper_messages",
    "build_writing_assistant_messages",
    "count_words",
    "derive_job_title",
    "extract_grounded_citations",
    "extract_json_object",
    "format_helper_copy_text",
    "format_helper_preview_markdown",
    "normalize_character_draft",
    "normalize_world_info_draft",
    "summarize_helper_counts",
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
