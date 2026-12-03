"""TASK-34100.2.2 AC#3: no OpenRouter id found missing ships again.

On 2026-12-03 OpenRouter's public ``GET https://openrouter.ai/api/v1/models``
(no key; 468 ids) did not list 9 of the 14 ids in the shipped
``[providers] OpenRouter`` catalog, the shipped ``[api_settings.openrouter]
model`` in its shipped casing (the list has only
``meta-llama/llama-3.1-8b-instruct``), or either handler fallback. A user who
picked one got 'model not found' on the first send. The replacements are ids
that list returned that day; ``Helper_Scripts/smoke_shipped_model_ids.py
--providers openrouter`` is the live half and re-checks them.

The config.py literal ``API_MODELS_BY_PROVIDER["OpenRouter"]`` is read from
source with ``ast``. Importing ``API_MODELS_BY_PROVIDER`` would compare the
template with itself: config.py rebinds that name from the parsed template
before anything reads it. The sibling pins' ``code_ids == template_ids``
checks (``test_shipped_google_catalog.py``,
``test_shipped_openai_anthropic_catalog.py``) have the same blind spot.

A value the user set in their own config is never rewritten: only the
shipped template and the code change.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tldw_chatbook.config import DEFAULT_CONFIG_FROM_TOML

_PACKAGE = Path(__file__).resolve().parents[2] / "tldw_chatbook"

#: Not listed by OpenRouter's public model list on 2026-12-03 (468 ids, exact
#: match including case). The first nine were in the shipped catalog; then
#: the shipped default in its shipped casing and the two handler fallbacks.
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


def _template_ids() -> list[str]:
    return list(DEFAULT_CONFIG_FROM_TOML["providers"]["OpenRouter"])


def _shipped_default() -> str:
    return DEFAULT_CONFIG_FROM_TOML["api_settings"]["openrouter"]["model"]


def test_the_shipped_template_list_names_no_missing_id() -> None:
    assert sorted(MISSING_FROM_OPENROUTER_LIST.intersection(_template_ids())) == []


def test_the_shipped_default_is_not_a_missing_id() -> None:
    assert _shipped_default() not in MISSING_FROM_OPENROUTER_LIST


def test_the_config_py_literal_equals_the_template_and_names_no_missing_id() -> None:
    literal = _config_py_openrouter_literal()

    assert literal == _template_ids()
    assert sorted(MISSING_FROM_OPENROUTER_LIST.intersection(literal)) == []


def test_no_handler_fallback_names_a_missing_id() -> None:
    """A send with no model configured reaches these. Each must also be an id
    the smoke script checks (the shipped default or a catalog id), so a
    fallback cannot drift out of the live check's sight."""
    fallbacks = {
        "openrouter.py": _openrouter_handler_fallback(),
        "Summarization_General_Lib.py": _summarizer_openrouter_fallback(),
    }
    checked_by_smoke = {_shipped_default(), *_template_ids()}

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
