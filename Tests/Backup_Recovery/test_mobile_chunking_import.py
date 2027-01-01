"""The lazy Chunking package exports the installed objects themselves."""

import importlib

import pytest

_EXPORTS = {
    **dict.fromkeys(
        (
            "Chunker",
            "improved_chunking_process",
            "chunk_for_embedding",
            "process_document_with_metadata",
            "DEFAULT_CHUNK_OPTIONS",
            "ENGINE_VERSION",
            "ChunkingError",
            "InvalidChunkingMethodError",
            "InvalidInputError",
            "LanguageDetectionError",
        ),
        "Chunk_Lib",
    ),
    **dict.fromkeys(
        (
            "LanguageChunkerFactory",
            "ChineseChunker",
            "JapaneseChunker",
            "DefaultChunker",
        ),
        "language_chunkers",
    ),
    **dict.fromkeys(("TokenBasedChunker", "create_token_chunker"), "token_chunker"),
}


def test_package_exports_are_the_installed_defining_objects():
    from tldw_chatbook import Chunking

    assert set(Chunking.__all__) == set(_EXPORTS) and len(Chunking.__all__) == 16
    assert set(_EXPORTS) <= set(dir(Chunking))
    for name, module in _EXPORTS.items():
        assert getattr(Chunking, name) is getattr(
            importlib.import_module("tldw_chatbook.Chunking." + module), name
        )


def test_unknown_names_and_native_submodule_loading():
    from tldw_chatbook import Chunking
    from tldw_chatbook.Chunking import _template_conversion, template_runtime

    assert _template_conversion is importlib.import_module(
        "tldw_chatbook.Chunking._template_conversion"
    )
    assert template_runtime is importlib.import_module(
        "tldw_chatbook.Chunking.template_runtime"
    )
    for name in (
        "not_an_export",
        "ChunkingTemplate",
        "ChunkingTemplateManager",
        "get_template_manager",
    ):
        with pytest.raises(AttributeError):
            getattr(Chunking, name)


def test_runtime_default_stays_frozen_after_real_module_import(monkeypatch, tmp_path):
    from Tests.Backup_Recovery.config_test_support import select_config_source
    from tldw_chatbook.Chunking import Chunk_Lib, token_chunker
    from tldw_chatbook.Chunking._shims import config as chunking_config

    selector = tmp_path / "config.toml"
    selector.write_text('[general]\nusers_name="shared"\n')
    selector.chmod(0o600)
    select_config_source(monkeypatch, selector, vars(chunking_config))

    baked = Chunk_Lib.DEFAULT_CHUNK_OPTIONS["summarize_system_prompt"]
    monkeypatch.setattr(token_chunker, "get_safe_import", lambda name: None)
    monkeypatch.setattr(
        Chunk_Lib, "get_internal_prompt", lambda *args, **kwargs: "LATER RESOLVER VALUE"
    )
    captured = []

    def dispatch(payload):
        captured.append(payload)
        return "summary"

    Chunk_Lib.Chunker().chunk_text(
        "Sentence one. Sentence two. Sentence three. " * 20,
        method="rolling_summarize",
        llm_call_function=dispatch,
        llm_api_config={},
    )
    assert captured
    joined = " ".join(str(row.get("system_message", "")) for row in captured)
    assert baked in joined and "LATER RESOLVER VALUE" not in joined
