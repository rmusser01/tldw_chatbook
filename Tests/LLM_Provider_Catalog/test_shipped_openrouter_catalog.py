"""TASK-34100.2.2 AC#3: no OpenRouter id found missing ships again.

On 2026-12-03 OpenRouter's public ``GET https://openrouter.ai/api/v1/models``
(no key; 468 ids) did not list 9 of the 14 ids in the shipped
``[providers] OpenRouter`` catalog, the shipped ``[api_settings.openrouter]
model`` in its shipped casing (the list has only
``meta-llama/llama-3.1-8b-instruct``), or either handler fallback. A user who
picked one got 'model not found' on the first send. The replacements are ids
that list returned that day; ``Helper_Scripts/smoke_shipped_model_ids.py
--providers openrouter`` is the live half and re-checks them.

The image-generation default (``[image_generation.openrouter] default_model``
and ``DEFAULT_OPENROUTER_IMAGE_MODEL``) is a shipped OpenRouter id too, held
to the same rule since review round r2 (N1): it went stale once already
(task-620: ``openai/gpt-image-1`` 404'd).

The config.py literal ``API_MODELS_BY_PROVIDER["OpenRouter"]`` is read from
source with ``ast``. Importing ``API_MODELS_BY_PROVIDER`` would compare the
template with itself: config.py rebinds that name from the parsed template
before anything reads it. The sibling pins' ``code_ids == template_ids``
checks (``test_shipped_google_catalog.py``,
``test_shipped_openai_anthropic_catalog.py``) have the same blind spot.

A value the user set in their own config is never rewritten: only the
shipped template and the code change. The last test loads a config rendered
with the old lists and shows it comes back unchanged, byte for byte.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from Tests.Backup_Recovery.config_test_support import install_config_source
from tldw_chatbook.config import CONFIG_TOML_CONTENT, DEFAULT_CONFIG_FROM_TOML

_PACKAGE = Path(__file__).resolve().parents[2] / "tldw_chatbook"

#: Not listed by OpenRouter's public model list on 2026-12-03 (468 ids, exact
#: match including case). The first nine were in the shipped catalog; then
#: the shipped default in its shipped casing and the two handler fallbacks;
#: then config.py's legacy ``openrouter_api`` default (review round r1, F1:
#: re-fetched 2026-12-03T21:01Z, 468 ids, still not listed); last, task-620's
#: retired image-generation default (review round r2, N1). The plain list
#: leaves out image-only models, so it could not show that one either way;
#: it is absent from ``GET /api/v1/models?output_modalities=all`` too (739
#: ids at 2026-12-03T22:39Z, image-only models included; code review item 1).
MISSING_FROM_OPENROUTER_LIST = frozenset(
    {
        "anthropic/claude-3.7-sonnet",
        "google/gemini-2.0-flash-001",
        "google/gemini-2.5-flash-preview",
        "deepseek/deepseek-chat-v3-0324:free",
        "anthropic/claude-sonnet-4",
        "deepseek/deepseek-r1:free",
        "anthropic/claude-3.7-sonnet:thinking",
        "google/gemini-flash-1.5-8b",
        "google/gemini-2.5-flash-preview-05-20",
        "meta-llama/Llama-3.1-8B-Instruct",
        "mistralai/mistral-7b-instruct:free",
        "mistralai/mistral-7b-instruct",
        "microsoft/wizardlm-2-8x22b",
        "openai/gpt-image-1",
    }
)


def _tree(relative: str) -> ast.Module:
    return ast.parse((_PACKAGE / relative).read_text(encoding="utf-8"))


def _config_py_openrouter_literal() -> list[str]:
    """``API_MODELS_BY_PROVIDER["OpenRouter"]`` as config.py's source writes it."""
    literals = [
        node.value
        for node in ast.walk(_tree("config.py"))
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "API_MODELS_BY_PROVIDER"
            for target in node.targets
        )
        and isinstance(node.value, ast.Dict)
        and any(
            isinstance(key, ast.Constant) and key.value == "OpenRouter"
            for key in node.value.keys
        )
    ]
    assert len(literals) == 1, "expected one API_MODELS_BY_PROVIDER literal"
    return list(ast.literal_eval(literals[0])["OpenRouter"])


def _openrouter_handler_fallback() -> str:
    """``chat_with_openrouter``'s ``openrouter_config.get("model", <fallback>)``."""
    fallbacks = [
        node.args[1].value
        for node in ast.walk(_tree("LLM_Calls/openrouter.py"))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "openrouter_config"
        and len(node.args) == 2
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "model"
        and isinstance(node.args[1], ast.Constant)
    ]
    assert len(fallbacks) == 1, "expected one openrouter model fallback"
    return fallbacks[0]


def _summarizer_openrouter_fallback() -> str:
    """The summarizer's ``_SummarizerChatSpec(endpoint="openrouter", default_model=...)``."""
    fallbacks = []
    for node in ast.walk(_tree("LLM_Calls/Summarization_General_Lib.py")):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_SummarizerChatSpec"
        ):
            continue
        keywords = {
            keyword.arg: keyword.value
            for keyword in node.keywords
            if isinstance(keyword.value, ast.Constant)
        }
        endpoint = keywords.get("endpoint")
        if endpoint is not None and endpoint.value == "openrouter":
            fallbacks.append(keywords["default_model"].value)
    assert len(fallbacks) == 1, "expected one openrouter summarizer spec"
    return fallbacks[0]


def _config_py_legacy_openrouter_default() -> str:
    """``load_settings()['openrouter_api']['model']`` when ``[API] openrouter_model`` is unset.

    config.py builds it as ``api_section_legacy.get("openrouter_model", <default>)``.
    Nothing reads that legacy dict today (review round r1, F1), but the id
    still ships in code, so it is held to the same rule.
    """
    defaults = [
        node.args[1].value
        for node in ast.walk(_tree("config.py"))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and len(node.args) == 2
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "openrouter_model"
        and isinstance(node.args[1], ast.Constant)
    ]
    assert len(defaults) == 1, "expected one [API] openrouter_model default"
    return defaults[0]


def _image_generation_code_default() -> str:
    """``Image_Generation/config.py``'s ``DEFAULT_OPENROUTER_IMAGE_MODEL``.

    The OpenRouter image adapter sends it when neither the request, the
    ``OPENROUTER_IMAGE_MODEL`` env var nor the config names a model.
    """
    defaults = [
        node.value.value
        for node in ast.walk(_tree("Image_Generation/config.py"))
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id == "DEFAULT_OPENROUTER_IMAGE_MODEL"
            for target in node.targets
        )
        and isinstance(node.value, ast.Constant)
    ]
    assert len(defaults) == 1, "expected one DEFAULT_OPENROUTER_IMAGE_MODEL"
    return defaults[0]


def _template_image_default() -> str:
    return DEFAULT_CONFIG_FROM_TOML["image_generation"]["openrouter"]["default_model"]


def _template_ids() -> list[str]:
    return list(DEFAULT_CONFIG_FROM_TOML["providers"]["OpenRouter"])


def _shipped_default() -> str:
    return DEFAULT_CONFIG_FROM_TOML["api_settings"]["openrouter"]["model"]


def test_the_shipped_template_list_names_no_missing_id() -> None:
    assert sorted(MISSING_FROM_OPENROUTER_LIST.intersection(_template_ids())) == []


def test_the_shipped_default_is_not_a_missing_id() -> None:
    assert _shipped_default() not in MISSING_FROM_OPENROUTER_LIST


def test_the_shipped_image_generation_default_is_not_a_missing_id() -> None:
    """Review round r2 (N1): ``[image_generation.openrouter] default_model``."""
    assert _template_image_default() not in MISSING_FROM_OPENROUTER_LIST


def test_the_config_py_literal_equals_the_template_and_names_no_missing_id() -> None:
    literal = _config_py_openrouter_literal()

    assert literal == _template_ids()
    assert sorted(MISSING_FROM_OPENROUTER_LIST.intersection(literal)) == []


def test_no_handler_fallback_names_a_missing_id() -> None:
    """A send with no model configured reaches the two handler fallbacks;
    config.py's legacy ``openrouter_api`` default has no reader today but
    ships all the same; an image generation with no model reaches
    ``DEFAULT_OPENROUTER_IMAGE_MODEL`` (review round r2, N1). Each must also
    be an id the smoke script checks (the shipped default, a catalog id or
    the template's image-generation default), so a fallback cannot drift out
    of the live check's sight."""
    fallbacks = {
        "openrouter.py": _openrouter_handler_fallback(),
        "Summarization_General_Lib.py": _summarizer_openrouter_fallback(),
        "config.py [API] openrouter_model": _config_py_legacy_openrouter_default(),
        "Image_Generation/config.py DEFAULT_OPENROUTER_IMAGE_MODEL": (
            _image_generation_code_default()
        ),
    }
    checked_by_smoke = {
        _shipped_default(),
        *_template_ids(),
        _template_image_default(),
    }

    assert {
        name: model
        for name, model in fallbacks.items()
        if model in MISSING_FROM_OPENROUTER_LIST
    } == {}
    assert {
        name: model
        for name, model in fallbacks.items()
        if model not in checked_by_smoke
    } == {}


# --- AC#1: "a user's own config is not rewritten" (review round r1, tev-4) ---
#
# The refresh changes only the shipped template and code; there is no
# migration. A config rendered from the template before the refresh keeps its
# lists and default, and loading it writes nothing back.

#: ``[providers] OpenRouter`` as shipped before TASK-34100.2.2.
_OLD_OPENROUTER = [
    "openai/gpt-4o-mini",
    "anthropic/claude-3.7-sonnet",
    "google/gemini-2.0-flash-001",
    "google/gemini-2.5-pro-preview",
    "google/gemini-2.5-flash-preview",
    "deepseek/deepseek-chat-v3-0324:free",
    "deepseek/deepseek-chat-v3-0324",
    "openai/gpt-4.1",
    "anthropic/claude-sonnet-4",
    "deepseek/deepseek-r1:free",
    "anthropic/claude-3.7-sonnet:thinking",
    "google/gemini-flash-1.5-8b",
    "mistralai/mistral-nemo",
    "google/gemini-2.5-flash-preview-05-20",
]
#: ``[providers] Moonshot`` as shipped before TASK-34100.3.3.
_OLD_MOONSHOT = [
    "kimi-k3",
    "kimi-latest",
    "kimi-thinking-preview",
    "moonshot-v1-auto",
    "moonshot-v1-8k",
    "moonshot-v1-32k",
    "moonshot-v1-128k",
    "moonshot-v1-8k-vision-preview",
    "moonshot-v1-32k-vision-preview",
    "moonshot-v1-128k-vision-preview",
    "kimi-k2-0711-preview",
]
#: ``[api_settings.openrouter] model`` as shipped before TASK-34100.2.2.
_OLD_OPENROUTER_DEFAULT = "meta-llama/Llama-3.1-8B-Instruct"


def _config_rendered_with_the_old_lists() -> str:
    """The rendered template with the three refreshed values put back."""
    text = CONFIG_TOML_CONTENT
    for pattern, replacement in (
        (r"^OpenRouter = \[.*\]$", "OpenRouter = " + json.dumps(_OLD_OPENROUTER)),
        (r"^Moonshot = \[.*\]$", "Moonshot = " + json.dumps(_OLD_MOONSHOT)),
        (
            r'^(\s*)model = "meta-llama/llama-3\.1-8b-instruct".*$',
            rf'\g<1>model = "{_OLD_OPENROUTER_DEFAULT}"',
        ),
    ):
        text, count = re.subn(pattern, replacement, text, flags=re.M)
        assert count == 1, f"expected one template line for {pattern}"
    return text


def test_a_users_config_with_the_old_lists_loads_them_unchanged_and_is_not_rewritten(
    tmp_path, monkeypatch
) -> None:
    config_path = tmp_path / "config.toml"
    rendered = _config_rendered_with_the_old_lists().encode("utf-8")
    config_path.write_bytes(rendered)
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(config_path))
    fresh = install_config_source(monkeypatch)

    fresh.load_cli_config_and_ensure_existence(force_reload=True)
    settings = fresh.load_settings(force_reload=True)

    assert settings["providers"]["OpenRouter"] == _OLD_OPENROUTER
    assert settings["providers"]["Moonshot"] == _OLD_MOONSHOT
    assert settings["api_settings"]["openrouter"]["model"] == _OLD_OPENROUTER_DEFAULT
    assert config_path.read_bytes() == rendered
