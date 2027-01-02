"""Shared provider-catalog display data.

Single source of truth for human display names and grouping of provider
config keys (task-180 / task-191). Consumed by the Settings screen and the
Console settings modal so both surfaces render identical labels; the
underlying config/readiness keys are never changed by this module.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any

from tldw_chatbook.provider_registry import ALL_RECORDS, normalize_provider_config_key

# task-180: single source of human display names for provider keys rendered
# in Settings and Console. Labels are display-only; the underlying
# config/readiness keys are unchanged so existing config files keep working.
#: Execution-only spellings of records whose readiness spelling is overridden
#: below (custom / custom_2 / local_mlx_lm); the record key is never a label key.
_EXECUTION_SPELLING_RECORD_KEYS = frozenset(
    {"custom-openai-api", "custom-openai-api-2", "mlx_lm"}
)
#: Labels that differ from ``ProviderRecord.display_name`` (an error-copy prefix),
#: or whose key has no record (TASK-36946.1). A parity test fails when an
#: override equals the record value, so this list cannot go stale.
_DISPLAY_NAME_OVERRIDES: dict[str, str] = {
    # UI label is longer than the error-copy name.
    "aphrodite": "Aphrodite Engine",
    "google": "Google Gemini",
    "koboldcpp": "KoboldCpp",
    "local_llm": "Local LLM (legacy generic)",
    "mistral": "Mistral AI (legacy alias)",
    "moonshot": "Moonshot AI",
    "oobabooga": "Text Generation WebUI (Oobabooga)",
    "tabbyapi": "TabbyAPI",
    # No record under this readiness spelling.
    "custom": "Custom OpenAI-compatible",
    "custom_2": "Custom OpenAI-compatible #2",
    "local_llamacpp": "llama.cpp (legacy alias)",
    "local_llamafile": "Llamafile",
    "local_mlx_lm": "MLX-LM (Apple silicon)",
    "local_ollama": "Ollama (legacy alias)",
    "local_onnx": "ONNX Runtime (local)",
    "local_transformers": "Transformers (local)",
    "local_vllm": "vLLM (legacy alias)",
    "mistralai": "Mistral AI",
}
PROVIDER_DISPLAY_NAMES: dict[str, str] = dict(
    sorted(
        {
            **{
                normalize_provider_config_key(record.key): record.display_name
                for record in ALL_RECORDS
                if record.key not in _EXECUTION_SPELLING_RECORD_KEYS
            },
            **_DISPLAY_NAME_OVERRIDES,
        }.items()
    )
)

PROVIDER_GROUP_CLOUD = "Cloud"
PROVIDER_GROUP_LOCAL = "Local"
PROVIDER_GROUP_CUSTOM = "Custom & legacy aliases"
PROVIDER_GROUP_ORDER = (
    PROVIDER_GROUP_CLOUD,
    PROVIDER_GROUP_LOCAL,
    PROVIDER_GROUP_CUSTOM,
)

# task-180: legacy/alias and custom keys stay selectable for config
# compatibility but sort last, so new users pick the canonical entry
# (llama_cpp over local_llamacpp, ollama over local_ollama, mistralai over
# mistral, vllm over local_vllm).
#: The built-in custom slots (``[api_settings.custom]``/``custom_2``), derived
#: from the custom-openai-api records' config keys (TASK-36946.1).
PROVIDER_CUSTOM_SLOT_KEYS = frozenset(
    normalize_provider_config_key(record.config_key)
    for record in ALL_RECORDS
    if record.key.startswith("custom-openai-api")
)
#: Which spelling is the legacy alias is UI taxonomy, not a record fact: this
#: list calls ``mistral`` legacy where the registry's canonical key is
#: ``mistral`` and ``mistralai`` its alias, and keeps ``local_llamafile`` /
#: ``local_mlx_lm`` (registry aliases) canonical, so it stays listed here.
_PROVIDER_LEGACY_ALIAS_KEYS = frozenset(
    {"local_llamacpp", "local_llm", "local_ollama", "local_vllm", "mistral"}
)
PROVIDER_CUSTOM_GROUP_KEYS = PROVIDER_CUSTOM_SLOT_KEYS | _PROVIDER_LEGACY_ALIAS_KEYS
#: The legacy aliases alone: the custom group minus the built-in custom slots,
#: which stay listable (ADR-343) while Console hides an alias unless it is
#: configured or current (ADR-311).
PROVIDER_LEGACY_ALIAS_KEYS = PROVIDER_CUSTOM_GROUP_KEYS - PROVIDER_CUSTOM_SLOT_KEYS
#: TASK-35578: said under a server's listing in Chat settings and the first-run
#: wizard's model step, whose picks never join a model list: a provider's
#: saved list (``[providers]``) or, for a named custom endpoint, its own list
#: (``custom_endpoints.<slug>.models``), which Settings edits only in Custom
#: endpoints. The controls are named as Settings names them
#: (``UI/Settings_Modules/saved_model_list.py`` and
#: ``providers_models_card.compose_custom_endpoints_children``).
_LISTED_PICK_NOTES = {
    False: (
        "A pick here is not added to the saved model list. To add one, use "
        "Settings ▸ Providers & Models{key} ▸ Advanced ▸ Saved model list: after "
        "Discover models, choose it in Default model and press s, or check it "
        "and press Add to model list."
    ),
    True: (
        "A pick here is not added to this endpoint's model list. To add one, use "
        "Settings ▸ Providers & Models{key} ▸ Advanced ▸ Custom endpoints: press "
        "Edit on this endpoint, add it to Models and press Save endpoint."
    ),
}


def listed_pick_note(*, entry: bool = False, settings_key: str = "") -> str:
    """Say that a pick from a server's listing joins no model list, and where
    one is added (TASK-35578).

    Args:
        entry: The listing is a named custom endpoint's (``custom-ep:<slug>``).
        settings_key: The key that opens Settings, where the surface has one
            (Chat settings passes " (F4)", as its other Settings pointers do).

    Returns:
        The note, naming the Settings controls that add a model to that list.
    """
    return _LISTED_PICK_NOTES[entry].format(key=settings_key)


def provider_display_name(
    provider_key: str, app_config: Mapping[str, object] | None = None
) -> str:
    """Return the human display name for a provider config key.

    Args:
        provider_key: Provider key in any saved spelling (``Llama_cpp``,
            ``local-llm``), or a ``custom-ep:<slug>`` registry id.
        app_config: Config holding the ADR-343 endpoint registry; when given,
            a registry id renders as its entry's ``display_name``.

    Returns:
        The mapped display name, or the key itself when unmapped so unknown
        providers stay identifiable rather than blank.
    """
    from tldw_chatbook.config import normalize_provider_config_key

    key = (provider_key or "").strip()
    if app_config is not None:
        # Lazy: the registry imports console_provider_support, which imports
        # this module.
        from tldw_chatbook.Chat.custom_endpoint_registry import entry_for

        entry = entry_for(app_config, key)
        if entry is not None:
            return entry.display_name
    return PROVIDER_DISPLAY_NAMES.get(normalize_provider_config_key(key), key)


#: TASK-47873: model files a local server may name its model by.
_MODEL_FILE_SUFFIXES = frozenset({".gguf", ".ggml", ".bin", ".safetensors", ".llamafile"})
#: Review r1: stems that tell no two model files apart ("Q4/model", "Q8/model");
#: r2: llama.cpp's quantize writes ggml-model-<type> ("7B/ggml-model-q4_0").
_GENERIC_MODEL_STEMS = frozenset({"model", "main"})
_GENERIC_MODEL_STEM_PREFIX = "ggml-model"


def readable_model_name(model: Any) -> str:
    """A model id that is a file path, as its file stem; any other id as is.

    llama.cpp names its model by the path it loaded, so the chip read
    '../../Language_Models/Qwen-38-27B/RVN-Q8_0-multilingual-mtp.gguf' and
    pushed context and cost off the status strip. Display only: requests
    send the exact id, and Switch model and the Inspector show it whole.
    A repository id ('meta-llama/Llama-3.1-8B') is no path and stays. A
    generic stem ('model', 'main', 'ggml-model*') keeps its folder: 'Q4/model'.

    Args:
        model: The model id, or None.

    Returns:
        The short name, the id unchanged, or "" for none.
    """
    text = "" if model is None else str(model).strip()
    path = PurePosixPath(text.replace("\\", "/"))
    path_like = (
        path.suffix.lower() in _MODEL_FILE_SUFFIXES
        or text.startswith(("/", "./", "../", "~/"))
        or re.match(r"[A-Za-z]:[\\/]", text) is not None
    )
    name = path.stem if path.suffix.lower() in _MODEL_FILE_SUFFIXES else path.name
    stem = name.casefold()
    generic = stem in _GENERIC_MODEL_STEMS or stem.startswith(_GENERIC_MODEL_STEM_PREFIX)
    if generic and path.parent.name:
        name = f"{path.parent.name}/{name}"
    return (name or text) if path_like else text
