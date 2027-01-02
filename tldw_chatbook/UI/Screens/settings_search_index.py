"""Setting-level search index for the Settings hub.

task-1715 introduced field-level "/" search (typing a setting's visible
label surfaces its category and Enter focuses the field). TASK-23109 moved
the index here and completed its coverage: every rendered value-editing
control in a category's detail pane must have a row, and the drift test
``test_every_rendered_setting_is_in_the_search_index`` (in
``Tests/UI/test_settings_search_index.py``) fails when a rendered setting
is missing, so the hand-maintained table cannot silently rot.

Labels mirror the visible row labels; a field may carry several rows when
users know it by more than one name.
"""

from __future__ import annotations

from ...state.settings_config_models import SettingsCategoryId

#: Library reader destinations rendered as per-destination Items pane/width
#: rows on the Appearance category (shared with settings_screen).
LIBRARY_READER_DESTINATIONS = (
    ("media", "Media"),
    ("collections", "Collections"),
    ("conversations", "Conversations"),
    ("notes", "Notes"),
    ("prompts", "Prompts"),
    ("skills", "Skills"),
)

# Task 3 (541 v2 UX AC3): RAG widget id -> guidance-group key. Mirrors the
# ids `_library_rag_field_selector` and the LIBRARY_RAG compose branch mint
# (search around "settings-library-rag-" in settings_screen.py). Used by
# `_rag_field_guidance_rows()` so the Scope Inspector follows the focused
# field; falls back to `_active_rag_scope_group` (the last-expanded
# Collapsible) when the focused widget isn't one of these.
RAG_FIELD_GROUP_BY_ID: dict[str, str] = {
    "settings-library-rag-search-mode": "search",
    "settings-library-rag-default-top-k": "search",
    "settings-library-rag-fts-top-k": "search",
    "settings-library-rag-vector-top-k": "search",
    "settings-library-rag-hybrid-alpha": "search",
    "settings-library-rag-score-threshold": "search",
    "settings-library-rag-include-citations": "search",
    "settings-library-rag-direct-library-tools": "search",
    "settings-library-rag-citation-style": "search",
    "settings-library-rag-snippet-max-chars": "search",
    "settings-library-rag-max-context-size": "search",
    "settings-library-rag-embedding-model": "embedding",
    "settings-library-rag-embedding-device": "embedding",
    "settings-library-rag-embedding-batch-size": "embedding",
    "settings-library-rag-embedding-max-length": "embedding",
    "settings-library-rag-chunk-size": "chunking",
    "settings-library-rag-chunk-overlap": "chunking",
    "settings-library-rag-chunking-method": "chunking",
    "settings-library-rag-distance-metric": "vector_store",
    "settings-library-rag-enable-reranking": "reranking",
    "settings-library-rag-reranker-provider": "reranking",
    "settings-library-rag-reranker-model": "reranking",
    "settings-library-rag-reranker-top-k": "reranking",
    "settings-library-rag-profile-select": "profile",
    "settings-library-rag-profile-set-active": "profile",
    "settings-library-rag-profile-clone": "profile",
    "settings-library-rag-profile-rename": "profile",
    "settings-library-rag-profile-delete": "profile",
    "settings-library-rag-index-backfill": "index",
}


def _rag_field_search_label(field_id: str) -> str:
    """Config-key-ish alias for a RAG field id (task-1715 field-level search).

    Args:
        field_id: A ``settings-library-rag-*`` widget id.

    Returns:
        The id suffix as a spaced title, e.g. "hybrid alpha".
    """
    return field_id.removeprefix("settings-library-rag-").replace("-", " ")


#: TASK-23109 review (finding 8): the RENDERED row label per RAG field --
#: the id-derived alias above stays as a second row, but the visible words
#: ("Hybrid balance", not "hybrid alpha") must be findable too. Fields
#: without an entry (the profile lifecycle buttons) keep the alias only.
RAG_FIELD_RENDERED_LABELS: dict[str, str] = {
    "settings-library-rag-search-mode": "Search mode",
    "settings-library-rag-default-top-k": "Default results",
    "settings-library-rag-fts-top-k": "Keyword results",
    "settings-library-rag-vector-top-k": "Vector results",
    "settings-library-rag-hybrid-alpha": "Hybrid balance",
    "settings-library-rag-score-threshold": "Min score",
    "settings-library-rag-include-citations": "Include citations",
    "settings-library-rag-citation-style": "Citation style",
    "settings-library-rag-snippet-max-chars": "Snippet chars",
    "settings-library-rag-max-context-size": "Context budget",
    "settings-library-rag-embedding-model": "Embedding model",
    "settings-library-rag-embedding-device": "Device",
    "settings-library-rag-embedding-batch-size": "Batch size",
    "settings-library-rag-embedding-max-length": "Max length",
    "settings-library-rag-chunk-size": "Chunk size",
    "settings-library-rag-chunk-overlap": "Chunk overlap",
    "settings-library-rag-chunking-method": "Method",
    "settings-library-rag-distance-metric": "Distance metric",
    "settings-library-rag-enable-reranking": "Enable reranking",
    "settings-library-rag-reranker-provider": "Reranker provider",
    "settings-library-rag-reranker-model": "Reranker model",
    "settings-library-rag-reranker-top-k": "Rerank results",
    "settings-library-rag-profile-select": "Profile",
}


#: TASK-23109 review (finding 5): every TTS provider configure form's
#: fields, as (field key, rendered label) per provider. The panel composes
#: only the DEFAULT provider's form, so the runtime drift guard cannot see
#: the other six -- this table is pinned against the panel SOURCE instead
#: (``test_speech_provider_form_fields_match_the_panel_source``). Widget id
#: = ``settings-speech-{provider}-{key.replace('_', '-')}`` (the panel's
#: ``_field_dom_id``).
SPEECH_TTS_PROVIDER_FORM_FIELDS: dict[str, tuple[tuple[str, str], ...]] = {
    "audio_cpp": (
        ("mode", "Server mode"),
        ("base_url", "Server URL (HTTP/HTTPS origin only)"),
        ("managed_setup_source", "Managed setup source"),
        ("guided_backend_preference", "Compute backend"),
        ("managed_startup_timeout_seconds", "Managed startup timeout (seconds)"),
        (
            "managed_health_check_interval_seconds",
            "Managed health interval (seconds)",
        ),
        ("managed_termination_grace_seconds", "Managed termination grace (seconds)"),
        ("guided_device", "Guided device index (blank = backend default)"),
        ("guided_threads", "Guided CPU threads (blank = server default)"),
        ("guided_max_request_body_bytes", "Guided max request body bytes"),
        ("guided_busy_timeout_ms", "Guided busy timeout (milliseconds)"),
        ("connect_timeout_seconds", "Connect timeout (seconds)"),
        ("synthesis_timeout_seconds", "Synthesis timeout (seconds)"),
        ("max_input_characters", "Max input characters"),
        ("max_response_bytes", "Max response bytes"),
        ("max_metadata_bytes", "Max metadata bytes"),
        ("max_catalog_models", "Max catalog models"),
        ("max_voices_per_model", "Max voices per model"),
        ("max_identifier_characters", "Max identifier characters"),
    ),
    "openai": (
        ("authentication_mode", "Authentication"),
        ("base_url", "Base URL"),
        ("organization_id", "Organization ID"),
    ),
    "elevenlabs": (
        ("output_format", "Output format"),
        ("stability", "Voice stability"),
        ("similarity_boost", "Similarity boost"),
        ("style", "Style"),
        ("speaker_boost", "Speaker boost"),
    ),
    "kokoro": (
        ("device", "Device"),
        ("use_onnx", "Use ONNX"),
        ("max_tokens", "Max tokens"),
        ("track_performance", "Performance tracking"),
    ),
    "chatterbox": (
        ("device", "Device"),
        ("temperature", "Temperature"),
        ("chunk_size", "Chunk size"),
        ("random_seed", "Random seed"),
        ("candidates", "Candidates"),
        ("validate_whisper", "Whisper validation"),
        ("preprocess_text", "Text preprocessing"),
        ("normalize_audio", "Audio normalization"),
        ("target_db", "Target dB"),
        ("max_chunk_size", "Max text chunk"),
        ("streaming", "Streaming"),
        ("stream_chunk_size", "Stream chunk size"),
        ("crossfade", "Crossfade"),
        ("crossfade_ms", "Crossfade duration (ms)"),
    ),
    "higgs": (
        ("device", "Device"),
        ("enable_flash_attention", "Enable flash attention"),
        ("dtype", "Data type"),
        ("max_reference_duration", "Max reference duration"),
        ("language", "Default language"),
        ("voice_cloning", "Voice cloning"),
        ("multi_speaker", "Multi-speaker"),
        ("speaker_delimiter", "Speaker delimiter"),
        ("track_performance", "Performance tracking"),
        ("max_new_tokens", "Max new tokens"),
        ("temperature", "Temperature"),
        ("top_p", "Top P"),
        ("repetition_penalty", "Repetition penalty"),
    ),
    "alltalk": (
        ("server_url", "Server URL"),
        ("language", "Default language"),
    ),
    "omnivoice": (
        ("model_root", "Model root"),
        ("voice_resource_directory", "Voice resource directory"),
        ("num_steps", "Diffusion steps"),
        ("guidance_scale", "Guidance (CFG)"),
        ("max_reference_duration", "Max reference duration"),
        ("language", "Default language"),
    ),
}


def _speech_provider_form_entries() -> tuple[tuple[str, str], ...]:
    """Index rows for every TTS provider configure form (finding 5)."""
    from ..Speech.settings_speech_tts import TTS_PROVIDER_LABELS

    entries: list[tuple[str, str]] = []
    for provider_id, fields in SPEECH_TTS_PROVIDER_FORM_FIELDS.items():
        provider_label = str(TTS_PROVIDER_LABELS.get(provider_id, provider_id))
        for field_key, label in fields:
            entries.append(
                (
                    f"settings-speech-{provider_id}-{field_key.replace('_', '-')}",
                    f"{provider_label} {label}",
                )
            )
    return tuple(entries)


#: task-1715: field-level search index -- "/" previously matched only
#: category names/descriptions/owned keys, so "threshold" found nothing
#: on a 23-category screen (critique r4 P1). Labels mirror the visible
#: row labels; Enter focuses the matched field.
FIELD_SEARCH_INDEX: dict[SettingsCategoryId, tuple[tuple[str, str], ...]] = {}

#: A disabled value field may name the control that enables it so search can
#: keep its promise to land on an actionable setting instead of stopping at a
#: disabled widget.
FIELD_SEARCH_DISABLED_FOCUS_FALLBACKS: dict[str, str] = {
    "settings-appearance-library-notes-files-tree-width": (
        "settings-appearance-library-media-custom-widths"
    ),
    "settings-console-audio-notifications-custom-path": (
        "settings-console-audio-notifications-mode"
    ),
    "settings-console-audio-notifications-custom-run-finished": (
        "settings-console-audio-notifications-mode"
    ),
    "settings-console-audio-notifications-custom-run-failed": (
        "settings-console-audio-notifications-mode"
    ),
    "settings-console-audio-notifications-custom-ask-user": (
        "settings-console-audio-notifications-mode"
    ),
    "settings-console-audio-notifications-custom-needs-approval": (
        "settings-console-audio-notifications-mode"
    ),
}


def _backend_field_entries(
    id_prefix: str,
    backend_labels: dict[str, str],
    field_schema: dict[str, tuple],
) -> tuple[tuple[str, str], ...]:
    """Index rows for a generation category's per-backend editor fields.

    Derived from the same ``FIELD_SCHEMA``/``BACKEND_LABELS`` tables the form
    builders render from (TASK-23109's durability requirement), so a new
    backend or field becomes searchable without touching this module.

    Args:
        id_prefix: "imagegen" or "videogen" (the widget-id family).
        backend_labels: ``BACKEND_LABELS`` from the category's helper module.
        field_schema: ``FIELD_SCHEMA`` from the same module.

    Returns:
        ``(widget_id, label)`` rows, backend label prefixed for scope.
    """
    entries: list[tuple[str, str]] = []
    for backend_id, backend_label in backend_labels.items():
        entries.append(
            (
                f"settings-{id_prefix}-enabled-{backend_id}",
                f"{backend_label} backend enabled",
            )
        )
        for spec in field_schema.get(backend_id, ()):
            entries.append(
                (
                    f"settings-{id_prefix}-field-{backend_id}-{spec.toml_key}",
                    f"{backend_label} {spec.label}",
                )
            )
    return tuple(entries)


def build_field_search_index() -> None:
    """(Re)build ``FIELD_SEARCH_INDEX`` from its per-category tables.

    Clears first (review cleanup): plain ``update()`` could never remove a
    stale category's rows on a rebuild.
    """
    from ...Chat.provider_catalog import provider_display_name
    from ...LLM_Provider_Catalog.model_catalog_settings import (
        AUTO_REFRESH_PROVIDER_LIST_KEYS,
    )
    from ..Settings_Modules.settings_image_gen_defaults import (
        _GLOBAL_FLOAT_FIELD_SPECS as _imagegen_float_specs,
        _GLOBAL_INT_FIELD_SPECS as _imagegen_int_specs,
        BACKEND_LABELS as _imagegen_backend_labels,
        FIELD_SCHEMA as _imagegen_field_schema,
    )
    from .settings_storage_defaults import STORAGE_FIELD_LABELS as _labels
    from ..Settings_Modules.settings_video_gen_defaults import (
        _GLOBAL_INT_FIELD_SPECS as _videogen_int_specs,
        BACKEND_LABELS as _videogen_backend_labels,
        FIELD_SCHEMA as _videogen_field_schema,
    )

    FIELD_SEARCH_INDEX.clear()
    FIELD_SEARCH_INDEX.update(
        {
            SettingsCategoryId.HOOKS: (
                ("settings-hooks-enabled", "Enable Console hooks"),
                ("settings-hooks-list", "Hook definitions and permissions"),
                ("settings-hooks-row-enabled", "Enable hook"),
                ("settings-hooks-name", "Hook display name"),
                ("settings-hooks-event", "Hook lifecycle event"),
                ("settings-hooks-command", "Hook command JSON argument array"),
                ("settings-hooks-matcher", "Hook tool matcher glob"),
                ("settings-hooks-timeout", "Hook timeout seconds"),
                ("settings-hooks-review", "Review saved hook permissions"),
            ),
            SettingsCategoryId.CONSOLE_BEHAVIOR: (
                (
                    "settings-console-show-model-thinking",
                    "Show model thinking",
                ),
                (
                    "settings-console-rail-layout-scope",
                    "Rail layout scope",
                ),
                (
                    "settings-console-rail-layout-scope",
                    "Global per workspace layout scope",
                ),
                (
                    "settings-console-stack-collapsed-rail-labels",
                    "Stack collapsed rail labels",
                ),
                (
                    "settings-console-stack-collapsed-rail-labels",
                    "Rail handle presentation",
                ),
                (
                    "settings-console-stack-collapsed-rail-labels",
                    "Stacked vertical Context Inspector",
                ),
                (
                    "settings-console-status-row-position-toggle",
                    "Status row placement",
                ),
                (
                    "settings-console-status-row-position-toggle",
                    "Status chips above below composer",
                ),
                ("settings-console-paste-collapse-threshold", "Threshold (chars)"),
                ("settings-console-max-parallel-runs", "Max parallel agent runs"),
                ("settings-console-tool-result-display-chars", "Display cap (chars)"),
                ("settings-console-sidechat-model", "Side chat model"),
                (
                    "settings-console-sidechat-prompt-template",
                    "Side chat prompt template",
                ),
                (
                    "settings-console-sidechat-prompt-template",
                    "More Details prompt",
                ),
                # TASK-33002.1: the field table's label, then older names.
                ("settings-console-context-budget-mode", "Budget strategy"),
                (
                    "settings-console-context-budget-mode",
                    "Conversation budget strategy",
                ),
                ("settings-console-context-budget-tokens", "Conversation max tokens"),
                ("settings-console-context-compaction-mode", "When limit nears"),
                (
                    "settings-console-context-compaction-representation",
                    "Compaction representation",
                ),
                (
                    "settings-console-context-trigger-percent",
                    "Compact at percent",
                ),
                ("settings-console-context-trigger-percent", "Compact at (%)"),
                (
                    "settings-console-context-target-percent",
                    "Reduce conversation to percent",
                ),
                (
                    "settings-console-context-target-percent",
                    "Reduce conversation to (%)",
                ),
                ("settings-console-context-target-percent", "Reduce context to (%)"),
                (
                    "settings-console-context-summary-max-tokens",
                    "Summary response max tokens",
                ),
                (
                    "settings-console-context-failure-behavior",
                    "If compaction fails",
                ),
                (
                    "settings-console-context-carry-forward-mode",
                    "Keep after compaction",
                ),
                # Capture finding 12: its button sits in a labelled row now.
                ("settings-console-context-edit-summary-prompt", "Summary prompt"),
                # TASK-23109 completion sweep: labels mirror the rendered rows.
                (
                    "settings-console-exchange-capture-enabled",
                    "Capture future provider exchanges",
                ),
                ("settings-console-exchange-capture-detail", "Capture detail"),
                (
                    "settings-console-trace-pii-redaction",
                    "Mask detected PII in traces",
                ),
                ("settings-console-trace-viewer-profile", "Trace viewer"),
                (
                    "settings-console-collapse-large-pastes-toggle",
                    "Collapse large pastes",
                ),
                ("settings-console-agent-max-total-tokens", "Token budget (per run)"),
                (
                    "settings-console-agent-max-wall-seconds",
                    "Wall-clock limit (seconds)",
                ),
                (
                    "settings-console-agent-max-tool-call-seconds",
                    "Per-tool-call limit (seconds)",
                ),
                ("settings-console-agent-max-model-turns", "Model turns (backstop)"),
                ("settings-console-agent-max-steps", "Steps (backstop)"),
                ("settings-console-agent-max-subagents", "Helpers per run"),
                ("settings-console-agent-max-subagents", "Sub-agents per run"),
                (
                    "settings-console-agent-max-subagent-result-chars",
                    "Helper result (chars)",
                ),
                (
                    "settings-console-agent-max-subagent-result-chars",
                    "Sub-agent result (chars)",
                ),
                ("settings-workflow-runs-enabled", "Enable workflow runs"),
                (
                    "settings-max-workflow-generations",
                    "Planning and execution phase attempts",
                ),
                ("settings-max-workflow-child-launches", "Task launches"),
                (
                    "settings-max-workflow-model-calls",
                    "Model calls including helpers",
                ),
                ("settings-max-workflow-budget-tokens", "Budget tokens"),
                (
                    "settings-max-workflow-output-tokens",
                    "Maximum output tokens per call",
                ),
                (
                    "settings-max-workflow-wall-seconds",
                    "Cumulative active seconds",
                ),
                ("settings-console-default-user-display-name", "Chat display name"),
                ("settings-console-default-streaming", "Streaming"),
                ("settings-console-default-temperature", "Temperature"),
                ("settings-console-default-top-p", "Top P"),
                ("settings-console-default-min-p", "Min P"),
                ("settings-console-default-top-k", "Top K"),
                ("settings-console-default-max-tokens", "Max tokens"),
                ("settings-console-default-max-tokens", "Response max tokens"),
                ("settings-console-default-seed", "Seed"),
                ("settings-console-default-presence-penalty", "Presence penalty"),
                ("settings-console-default-frequency-penalty", "Frequency penalty"),
                ("settings-console-default-reasoning-effort", "Reasoning effort"),
                ("settings-console-default-reasoning-summary", "Reasoning summary"),
                ("settings-console-default-verbosity", "Verbosity"),
                ("settings-console-default-thinking-effort", "Thinking"),
                ("settings-console-default-thinking-effort", "Thinking effort"),
                ("settings-console-default-thinking-budget-tokens", "Thinking budget"),
                (
                    "settings-console-default-thinking-budget-tokens",
                    "Thinking budget tokens",
                ),
                ("settings-console-default-thinking-budget-tokens", "Think budget"),
                (
                    "settings-console-background-effect-enabled",
                    "Enable background effects",
                ),
                ("settings-console-background-effect-type", "Background effect"),
                ("settings-console-background-effect-scope", "Background effect scope"),
                (
                    "settings-console-background-effect-intensity",
                    "Background effect intensity",
                ),
                (
                    "settings-console-background-effect-fps",
                    "Background effect frame rate",
                ),
                # TASK-18925: the OS-notifications group's four toggles,
                # indexed like the background-effects rows above them.
                ("settings-console-os-notifications-enabled", "OS notifications"),
                (
                    "settings-console-os-notifications-enabled",
                    "Enable OS notifications",
                ),
                (
                    "settings-console-os-notifications-run-finished",
                    "Notify run finished",
                ),
                ("settings-console-os-notifications-run-failed", "Notify run failed"),
                (
                    "settings-console-os-notifications-needs-approval",
                    "Notify needs approval",
                ),
                # ADR-383: Console audio notifications section (15 persisted settings).
                ("settings-console-audio-notifications-enabled", "Audio notifications"),
                (
                    "settings-console-audio-notifications-enabled",
                    "Enable audio notifications",
                ),
                ("settings-console-audio-notifications-mode", "Audio sound mode"),
                ("settings-console-audio-notifications-mode", "Audio chime mode"),
                (
                    "settings-console-audio-notifications-focus-policy",
                    "Audio when to play",
                ),
                (
                    "settings-console-audio-notifications-focus-policy",
                    "Audio focus policy",
                ),
                ("settings-console-audio-notifications-volume", "Audio volume (%)"),
                ("settings-console-audio-notifications-cooldown", "Audio cooldown (s)"),
                (
                    "settings-console-audio-notifications-suppress-speech",
                    "Mute for TTS or dictation",
                ),
                (
                    "settings-console-audio-notifications-suppress-speech",
                    "Suppress while speaking or dictating",
                ),
                (
                    "settings-console-audio-notifications-run-finished",
                    "Sound: turn finished",
                ),
                (
                    "settings-console-audio-notifications-run-failed",
                    "Sound: turn failed",
                ),
                (
                    "settings-console-audio-notifications-ask-user",
                    "Sound: agent question",
                ),
                (
                    "settings-console-audio-notifications-needs-approval",
                    "Sound: approval needed",
                ),
                (
                    "settings-console-audio-notifications-custom-path",
                    "Custom sound file",
                ),
                (
                    "settings-console-audio-notifications-custom-run-finished",
                    "Turn finished custom sound",
                ),
                (
                    "settings-console-audio-notifications-custom-run-failed",
                    "Turn failed custom sound",
                ),
                (
                    "settings-console-audio-notifications-custom-ask-user",
                    "Agent question custom sound",
                ),
                (
                    "settings-console-audio-notifications-custom-needs-approval",
                    "Approval needed custom sound",
                ),
                (
                    "settings-console-audio-notifications-test-kind",
                    "Preview event",
                ),
                # Review finding 5: a toggle with no labeled row (a Checkbox
                # since capture finding 12), indexed by hand.
                (
                    "settings-console-remote-images-toggle",
                    "Render images linked in assistant replies",
                ),
                ("settings-console-remote-images-toggle", "Render linked images"),
                ("settings-console-remote-images-toggle", "Remote images"),
            ),
            SettingsCategoryId.APPEARANCE: (
                # TASK-32948: read-only row; its button opens the picker.
                ("settings-appearance-open-theme", "Theme"),
                ("settings-appearance-palette-theme-limit", "Palette limit (themes)"),
                ("settings-appearance-font-size", "Web font size (px)"),
                ("settings-appearance-density", "Density"),
                ("settings-appearance-transcript-style", "Console transcript"),
                (
                    "settings-appearance-character-expression-mode",
                    "Character expressions Dynamic Static",
                ),
                ("settings-appearance-animations-enabled", "Animations"),
                # TASK-23109: the setting the critique could not find by name.
                ("settings-appearance-reduce-motion", "Reduce motion"),
                ("settings-appearance-ascii-glyphs", "ASCII glyphs"),
                ("settings-appearance-smooth-scrolling", "Smooth scrolling"),
                (
                    "settings-appearance-library-media-library-open",
                    "Shared Library rail",
                ),
                (
                    "settings-appearance-library-media-custom-widths",
                    "Shared Library rail width mode",
                ),
                (
                    "settings-appearance-library-media-library-width",
                    "Preferred rail width",
                ),
                (
                    "settings-appearance-library-media-library-width",
                    "Preferred Library rail width",
                ),
                (
                    "settings-appearance-library-notes-files-tree-open",
                    "Folder Files tree pane",
                ),
                (
                    "settings-appearance-library-notes-files-tree-width",
                    "Folder Files tree width",
                ),
                *(
                    (
                        f"settings-appearance-library-{destination}-items-{suffix}",
                        f"{label} Items {description}",
                    )
                    for destination, label in LIBRARY_READER_DESTINATIONS
                    for suffix, description in (
                        ("open", "pane"),
                        ("width", "width"),
                    )
                ),
            ),
            SettingsCategoryId.PROVIDERS_MODELS: (
                # TASK-33007.2: the one-row Provider control; the Select
                # behind it is a hidden adapter.
                ("settings-provider-search", "Provider"),
                ("settings-provider-search", "Google Gemini provider"),
                ("settings-provider-search", "Anthropic Claude Opus provider"),
                ("settings-provider-search", "OpenAI provider"),
                ("settings-provider-search", "Ollama local provider"),
                ("settings-provider-search", "llama.cpp local provider"),
                ("settings-provider-search", "vLLM local provider"),
                ("settings-provider-search", "MLX LM local provider"),
                ("settings-provider-search", "LM Studio local provider"),
                ("settings-provider-search", "Local provider"),
                ("settings-provider-api-mode", "API mode"),
                (
                    "settings-provider-api-mode",
                    "api_settings.<provider>.api_mode",
                ),
                # TASK-33007.3: the picker's field; the Input behind it is a
                # hidden adapter holding the model id.
                ("model-search-picker-input", "Model"),
                ("settings-provider-endpoint-value", "Endpoint"),
                ("settings-provider-api-key", "API key"),
                ("settings-provider-credential-env-var", "Env var"),
                ("settings-model-context-window", "Model context window tokens"),
                # TASK-23109 completion sweep: model-catalog refresh controls.
                (
                    "settings-model-catalog-auto-refresh",
                    "Auto-refresh model lists on startup",
                ),
                ("settings-model-catalog-stale-hours", "Refresh after (hours)"),
                *(
                    entry
                    for provider in AUTO_REFRESH_PROVIDER_LIST_KEYS
                    for entry in (
                        (
                            f"settings-mc-auto-{provider.lower()}",
                            f"{provider_display_name(provider)} auto-refresh model list",
                        ),
                        (
                            f"settings-mc-write-{provider.lower()}",
                            f"{provider_display_name(provider)} save fetched models to config",
                        ),
                    )
                ),
                # Model profile (per provider+model) sampling overrides.
                ("settings-model-profile-temperature", "Temperature"),
                ("settings-model-profile-top-p", "Top P"),
                ("settings-model-profile-min-p", "Min P"),
                ("settings-model-profile-top-k", "Top K"),
                ("settings-model-profile-max-tokens", "Max tokens"),
                ("settings-model-profile-max-tokens", "Response max tokens"),
                ("settings-model-profile-seed", "Seed"),
                ("settings-model-profile-presence-penalty", "Presence penalty"),
                ("settings-model-profile-frequency-penalty", "Frequency penalty"),
                ("settings-model-profile-reasoning-effort", "Reasoning effort"),
                ("settings-model-profile-reasoning-summary", "Reasoning summary"),
                ("settings-model-profile-verbosity", "Verbosity"),
                ("settings-model-profile-thinking-effort", "Thinking"),
                ("settings-model-profile-thinking-effort", "Thinking effort"),
                ("settings-model-profile-thinking-budget-tokens", "Thinking budget"),
                (
                    "settings-model-profile-thinking-budget-tokens",
                    "Thinking budget tokens",
                ),
                ("settings-model-profile-thinking-budget-tokens", "Think budget"),
                ("settings-model-profile-streaming", "Streaming"),
                # TASK-33007.6: the Prompt-cache snapshots disclosure's fields
                # (ADR-119); '/' opens the closed disclosure it lands in.
                ("settings-snapshot-enabled", "Enable prompt-cache snapshots"),
                ("settings-snapshot-keep", "Snapshot keep count"),
                ("settings-cep-new", "New custom endpoint"),
                ("settings-cep-new", "Add custom OpenAI-compatible proxy endpoint"),
            ),
            SettingsCategoryId.SPEECH_TTS: (
                ("settings-speech-default-provider", "Default TTS Provider"),
                ("settings-speech-model-value", "TTS model"),
                ("settings-speech-model-value", "Model value"),
                ("settings-speech-voice-value", "TTS voice"),
                ("settings-speech-voice-value", "Voice value"),
                # The raw id stays in the SEARCH vocabulary only (power users
                # grep by config id); visible descriptions use "audio.cpp".
                ("settings-speech-configure-provider", "audio.cpp audio_cpp"),
                ("settings-speech-configure-provider", "OpenAI"),
                ("settings-speech-configure-provider", "ElevenLabs"),
                ("settings-speech-configure-provider", "Kokoro"),
                ("settings-speech-configure-provider", "Chatterbox"),
                ("settings-speech-configure-provider", "Higgs"),
                ("settings-speech-configure-provider", "AllTalk"),
                ("settings-speech-configure-provider", "Configure Provider"),
                # TASK-23109 completion sweep: labels mirror the rendered rows.
                ("settings-speech-default-profile", "Default voice profile"),
                ("settings-speech-model-policy", "Model policy"),
                ("settings-speech-voice-policy", "Voice policy"),
                ("settings-speech-output-format", "Output format"),
                ("settings-speech-speed", "Speed"),
                ("settings-speech-speed", "Speech speed"),
                # Review finding 5: every provider configure form's fields,
                # derived from SPEECH_TTS_PROVIDER_FORM_FIELDS (source-pinned
                # against the panel; only the default provider's form mounts).
                *_speech_provider_form_entries(),
                (
                    "settings-speech-realtime-enabled",
                    "Enable realtime voice engine",
                ),
                ("settings-speech-realtime-provider", "Realtime provider"),
                ("settings-speech-realtime-model", "Realtime model"),
                ("settings-speech-realtime-voice", "Realtime voice (optional)"),
                (
                    "settings-speech-realtime-idle-timeout-minutes",
                    "Realtime idle timeout (minutes)",
                ),
                ("settings-speech-realtime-turn-detection", "Turn detection"),
                ("settings-speech-realtime-vad-threshold", "VAD threshold"),
                (
                    "settings-speech-realtime-vad-silence-ms",
                    "End-of-turn silence",
                ),
                ("settings-speech-realtime-handsfree-engine", "Hands-free engine"),
                # WF10: discoverability keywords for dictation, STT, and meetings.
                ("settings-speech-default-provider", "Dictation"),
                ("settings-speech-default-provider", "Transcription"),
                ("settings-speech-default-provider", "STT"),
                ("settings-speech-default-provider", "Meetings"),
                ("settings-speech-default-provider", "Diarization"),
            ),
            SettingsCategoryId.STORAGE: tuple(
                (f"settings-storage-{name.replace('_', '-')}", label)
                for name, label in _labels.items()
            ),
            SettingsCategoryId.WORKSPACES: (
                ("settings-workspace-create", "SSH folders"),
                ("settings-workspace-create", "Remote folder"),
                ("settings-workspace-create", "SFTP"),
                ("settings-workspace-create", "ssh-filesystem"),
                ("settings-workspace-create", "console_ssh"),
            ),
            SettingsCategoryId.PRIVACY_SECURITY: (
                # TASK-34100.4: the Encryption card's password-gated actions.
                ("settings-encryption-enable", "Encrypt API keys"),
                ("settings-encryption-change", "Change master password"),
                ("settings-encryption-disable", "Turn off encryption"),
                ("settings-raw-cli-permitted", "Allow raw CLI host access"),
            ),
            SettingsCategoryId.NETWORK: (
                ("settings-network-ssl-mode", "Certificate verification"),
                ("settings-network-ca-path", "CA bundle path"),
            ),
            SettingsCategoryId.LIBRARY_RAG: (
                # Rendered labels first (finding 8: "Hybrid balance" must be
                # findable, not only the id-derived "hybrid alpha"); the
                # id-derived alias rows keep config-key vocabulary working.
                *RAG_FIELD_RENDERED_LABELS.items(),
                *(
                    (field_id, _rag_field_search_label(field_id))
                    for field_id in RAG_FIELD_GROUP_BY_ID
                ),
                # TASK-23109: Console-integration toggles rendered above the
                # profile editor (not part of the profile field-group map).
                (
                    "settings-library-rag-auto-retrieve-default",
                    "Automatic retrieval",
                ),
                (
                    "settings-library-rag-assistant-access-default",
                    # TASK-25732: one noun for this permission everywhere --
                    # the Console chip says "Agent access off", and "Assistant"
                    # already names the persona in that same status strip.
                    "Agent Library access",
                ),
                (
                    "settings-library-rag-assistant-access-default",
                    # Alias: renaming must not cost anyone who searches the
                    # wording this control shipped under.
                    "Assistant Library access",
                ),
            ),
            SettingsCategoryId.SPLASH_SCREEN: (
                ("settings-splash-enabled", "Splash screen enabled"),
                ("settings-splash-default-select", "Default splash card"),
                ("settings-splash-default-select", "Default card"),
                ("settings-splash-show-progress", "Show progress"),
                ("settings-splash-skip-on-keypress", "Skip on keypress"),
                ("settings-splash-duration", "Splash duration (s)"),
                ("settings-splash-animation-speed", "Animation speed"),
            ),
            SettingsCategoryId.THEME: (
                # TASK-32948: searching "theme" lands on the picker list.
                ("settings-theme-list", "Theme"),
                ("settings-theme-name", "Theme name"),
                ("settings-theme-dark-mode", "Dark theme"),
                ("settings-theme-color-primary", "Primary color"),
                ("settings-theme-color-secondary", "Secondary color"),
                ("settings-theme-color-accent", "Accent color"),
                ("settings-theme-color-background", "Background color"),
                ("settings-theme-color-surface", "Surface color"),
                ("settings-theme-color-panel", "Panel color"),
                ("settings-theme-color-foreground", "Foreground color"),
                ("settings-theme-color-success", "Success color"),
                ("settings-theme-color-warning", "Warning color"),
                ("settings-theme-color-error", "Error color"),
            ),
            SettingsCategoryId.IMAGE_GENERATION: (
                ("settings-imagegen-default_backend", "Default image backend"),
                ("settings-imagegen-default_backend", "Default backend"),
                *_backend_field_entries(
                    "imagegen", _imagegen_backend_labels, _imagegen_field_schema
                ),
                ("settings-imagegen-context_llm_enabled", "Context LLM"),
                *(
                    (f"settings-imagegen-{key}", label)
                    for key, label, _minimum in (
                        *_imagegen_int_specs,
                        *_imagegen_float_specs,
                    )
                ),
            ),
            # Review finding 5: the Agents form was entirely unindexed. The
            # runtime drift guard is blind here by construction (its harness
            # pins chachanotes_db=None, so AgentsSettingsPanel composes only
            # a notice) -- declared in the guard's HARNESS_BLIND_CATEGORIES.
            SettingsCategoryId.AGENTS: (
                (
                    "agents-full-tools-checkbox",
                    "Full agent tools (enable sub-agents)",
                ),
                (
                    "agents-quick-local-provider",
                    "Orchestrator local worker provider",
                ),
                (
                    "agents-quick-local-model",
                    "Orchestrator local worker model",
                ),
                (
                    "agents-quick-create-implementer",
                    "Create/update implementer preset (local worker)",
                ),
                (
                    "agents-quick-allow-override",
                    "Allow orchestrator ad-hoc local overrides",
                ),
                ("agents-name-input", "Agent name"),
                ("agents-description-input", "Agent description"),
                (
                    "agents-instructions-area",
                    "Agent instructions (appended to the sub-agent prompt)",
                ),
                ("agents-model-input", "Agent model override"),
                ("agents-provider-select", "Agent provider (sub-agent routing)"),
                ("agents-params-area", "Agent sampling params"),
                ("agents-fallback-models-area", "Agent fallback models"),
                ("agents-wall-seconds-input", "Child time cap (seconds)"),
                ("agents-tools-input", "Agent tools"),
                ("agents-enabled-switch", "Agent enabled"),
                (
                    "agents-default-provider-select",
                    "Sub-agent default provider (routing)",
                ),
                (
                    "agents-default-model-input",
                    "Sub-agent default model (routing)",
                ),
                (
                    "agents-override-enabled-checkbox",
                    "Allow ad-hoc spawn overrides",
                ),
                (
                    "agents-override-allowlist-area",
                    "Spawn override allowlist (routing)",
                ),
                (
                    "agents-max-live-input",
                    "Max concurrent sub-agents",
                ),
                (
                    "agents-child-wall-seconds-input",
                    "Sub-agent wall-clock cap (seconds)",
                ),
                ("agents-review-preset", "Code review team reviewer preset"),
                ("agents-review-focus", "Code review team focus"),
                ("agents-review-verifier", "Code review team verifier preset"),
            ),
            SettingsCategoryId.VIDEO_GENERATION: (
                ("settings-videogen-default_backend", "Default video backend"),
                ("settings-videogen-default_backend", "Default backend"),
                *_backend_field_entries(
                    "videogen", _videogen_backend_labels, _videogen_field_schema
                ),
                ("settings-videogen-retention", "Video retention"),
                (
                    "settings-videogen-confirm_cost_estimate",
                    "Confirm cost before paid generation",
                ),
                *(
                    (f"settings-videogen-{key}", label)
                    for key, label, _minimum in _videogen_int_specs
                ),
            ),
        }
    )
    # TASK-33003.14: Console Behavior's generation fallbacks carry Providers &
    # Models' labels, and Providers & Models wins the tie, so each also answers
    # to its section's name: '/fallback temperature' lands on the fallback.
    console = FIELD_SEARCH_INDEX[SettingsCategoryId.CONSOLE_BEHAVIOR]
    FIELD_SEARCH_INDEX[SettingsCategoryId.CONSOLE_BEHAVIOR] = console + tuple(
        (field_id, f"Global fallback {label}")
        for field_id, label in console
        if field_id.startswith("settings-console-default-")
    )


build_field_search_index()
