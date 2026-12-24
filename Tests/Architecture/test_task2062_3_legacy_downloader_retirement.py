"""TASK-2062.3 browser-retirement and preservation ratchets."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_chatbook.config import DEFAULT_CONFIG_FROM_TOML
from tldw_chatbook.Event_Handlers.LLM_Management_Events.llm_management_events_transformers import (
    TRANSFORMERS_BUTTON_HANDLERS,
)
from tldw_chatbook.UI.LLM_Management_Window import LLMManagementWindow
from tldw_chatbook.UI.Screens.llm_screen import MODELS_RAIL_SECTIONS

ROOT = Path(__file__).resolve().parents[2]
PRODUCTION_ROOT = ROOT / "tldw_chatbook"
TRANSFORMERS_EVENTS_PATH = (
    PRODUCTION_ROOT
    / "Event_Handlers/LLM_Management_Events/llm_management_events_transformers.py"
)
RETIRED_FILES = (
    PRODUCTION_ROOT / "LLM_Calls/huggingface_api.py",
    *(
        PRODUCTION_ROOT / "Widgets/HuggingFace" / name
        for name in (
            "__init__.py",
            "model_browser_widget.py",
            "model_search_widget.py",
            "model_card_viewer.py",
            "download_manager.py",
            "local_models_widget.py",
        )
    ),
)
RETIRED_MODULES = (
    "tldw_chatbook.LLM_Calls.huggingface_api",
    "tldw_chatbook.Widgets.HuggingFace.model_browser_widget",
    "tldw_chatbook.Widgets.HuggingFace.model_search_widget",
    "tldw_chatbook.Widgets.HuggingFace.model_card_viewer",
    "tldw_chatbook.Widgets.HuggingFace.download_manager",
    "tldw_chatbook.Widgets.HuggingFace.local_models_widget",
)


def _production_python_with(needle: str) -> tuple[str, ...]:
    return tuple(
        path.relative_to(ROOT).as_posix()
        for path in PRODUCTION_ROOT.rglob("*.py")
        if needle in path.read_text(encoding="utf-8")
    )


def _rail_keys() -> tuple[str, ...]:
    return tuple(key for _section, rows in MODELS_RAIL_SECTIONS for key, _label in rows)


def test_legacy_models_downloader_files_are_retired() -> None:
    """Reject any surviving legacy downloader file."""
    assert not [path.relative_to(ROOT) for path in RETIRED_FILES if path.exists()]


@pytest.mark.parametrize("module_name", RETIRED_MODULES)
def test_legacy_models_downloader_modules_are_not_importable(module_name: str) -> None:
    """Keep every retired downloader module non-importable.

    Args:
        module_name: Retired import path under test.
    """
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module_name)


@pytest.mark.parametrize(
    "retired_reference",
    (
        "Widgets.HuggingFace",
        "HuggingFaceModelBrowser",
        "ModelSearchWidget",
        "ModelCardViewer",
        "DownloadManager",
        "LocalModelsWidget",
        "LLM_Calls.huggingface_api",
    ),
)
def test_production_has_no_legacy_browser_reference(retired_reference: str) -> None:
    """Reject production references to retired browser owners.

    Args:
        retired_reference: Retired symbol or module fragment under test.
    """
    assert _production_python_with(retired_reference) == ()


def test_models_rail_and_view_mapping_have_no_legacy_browser_destination() -> None:
    """Keep the retired browser absent from Models navigation and view routing."""
    view_mapping = LLMManagementWindow(None).view_mapping
    assert "download-models" not in _rail_keys()
    assert "download-models" not in view_mapping
    assert "llm-view-download-models" not in view_mapping.values()


def test_production_has_no_retired_download_models_empty_state_action() -> None:
    """Keep production empty states free of the retired download action."""
    assert _production_python_with("empty-state-download-models") == ()


def test_installed_external_and_remote_rail_destinations_remain() -> None:
    """Preserve the Installed, External, and Remote Models destinations."""
    keys = _rail_keys()
    assert "installed" in keys
    assert "external" in keys
    assert "remote" in keys


@pytest.mark.asyncio
async def test_configured_legacy_download_root_still_reaches_installed_view(
    monkeypatch,
) -> None:
    """Mount the real Installed view with a non-default, home-relative scan path."""
    from tldw_chatbook.UI.Screens.model_installed_view import InstalledView

    app = Mock(
        app_config={"llm_management": {"model_download_dir": "~/legacy-gguf"}},
        _llamacpp_projector_draft=None,
    )
    window = LLMManagementWindow(app)
    pane = AsyncMock()
    monkeypatch.setattr(window, "query_one", Mock(return_value=pane))
    monkeypatch.setattr(window, "call_after_refresh", Mock())

    await window._mount_deferred_views("installed")

    pane.mount.assert_awaited_once()
    (view,) = pane.mount.await_args.args
    assert isinstance(view, InstalledView)
    assert view._legacy_dir == Path.home() / "legacy-gguf"


def test_transformers_local_directory_controls_remain() -> None:
    """Preserve Transformers local directory browse and list controls."""
    source = (PRODUCTION_ROOT / "UI/LLM_Management_Window.py").read_text(
        encoding="utf-8"
    )
    for fragment in (
        'id="transformers-models-dir-path"',
        '"Browse Dir",',
        'id="transformers-browse-models-dir-button"',
        '"List Local Models",',
        'id="transformers-list-local-models-button"',
    ):
        assert fragment in source


def test_transformers_cache_hint_uses_optional_dependency_guard() -> None:
    """Keep the surviving cache hint behind the shared optional-deps guard."""
    source = TRANSFORMERS_EVENTS_PATH.read_text(encoding="utf-8")

    assert 'get_safe_import("huggingface_hub")' in source
    assert 'importlib.import_module("huggingface_hub.constants")' in source
    assert "from huggingface_hub import" not in source


def test_transformers_direct_downloader_is_retired() -> None:
    """Keep every Transformers direct-download control and handler retired."""
    window_source = (PRODUCTION_ROOT / "UI/LLM_Management_Window.py").read_text(
        encoding="utf-8"
    )
    events_source = TRANSFORMERS_EVENTS_PATH.read_text(encoding="utf-8")

    for fragment in (
        '"Download New Model:"',
        'id="transformers-download-repo-id"',
        'id="transformers-download-revision"',
        'id="transformers-download-model-button"',
    ):
        assert fragment not in window_source

    for fragment in (
        "_valid_huggingface_repo_id",
        "_valid_huggingface_revision",
        "run_transformers_model_download_worker",
        "handle_transformers_download_model_button_pressed",
        "subprocess.Popen",
        "functools.partial",
        "target_model_specific_dir.mkdir",
        '"huggingface-cli"',
    ):
        assert fragment not in events_source

    assert set(TRANSFORMERS_BUTTON_HANDLERS) == {
        "transformers-list-local-models-button",
        "transformers-browse-models-dir-button",
    }


def test_llamacpp_and_llamafile_external_gguf_controls_remain() -> None:
    """Preserve External GGUF controls for llama.cpp and llamafile."""
    source = (PRODUCTION_ROOT / "UI/LLM_Management_Window.py").read_text(
        encoding="utf-8"
    )
    assert LLMManagementWindow.GGUF_PROVIDERS == ("llamacpp", "llamafile")
    assert '"External GGUF", GGUFSourceMode.EXTERNAL.value' in source
    for fragment in (
        'id=f"{provider}-gguf-source-mode"',
        'id=f"{provider}-model-path"',
        'id=f"{provider}-browse-model-button"',
    ):
        assert fragment in source


@pytest.mark.bootstrap_profile
def test_remote_acquisition_and_hugging_face_inference_owners_remain() -> None:
    """Preserve managed remote acquisition and Hugging Face inference owners."""
    remote_view = importlib.import_module("tldw_chatbook.UI.Screens.model_remote_view")
    remote_adapter = importlib.import_module(
        "tldw_chatbook.Model_Artifacts.remote_huggingface"
    )
    llm_api = importlib.import_module("tldw_chatbook.LLM_Calls.LLM_API_Calls")
    summarization = importlib.import_module(
        "tldw_chatbook.LLM_Calls.Summarization_General_Lib"
    )

    assert hasattr(remote_view, "RemoteView")
    assert hasattr(remote_adapter, "HuggingFaceRemoteAdapter")
    assert hasattr(llm_api, "chat_with_huggingface")
    # TASK-34895: the per-provider summarize_with_* functions are gone; HF
    # inference now rides the shared chat dispatch (spec-keyed).
    assert hasattr(summarization, "_summarize_via_chat_api")
    assert "huggingface" in summarization._SUMMARIZER_CHAT_SPECS


PASSIVE_MODEL_PATH_FILES = (
    "tldw_chatbook/Backup_Recovery/config_adapter.py",
    "tldw_chatbook/Backup_Recovery/detached_layout.py",
    "tldw_chatbook/Backup_Recovery/inventory.py",
)


def _assert_model_download_dir_role(relative_path: str, source: str) -> ast.AST:
    tree = ast.parse(source)
    literals = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and node.value == "model_download_dir"
    ]
    assert len(literals) == 1
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    ancestors = []
    node = literals[0]
    while node in parents:
        node = parents[node]
        ancestors.append(node)
    owner = next(
        (
            node
            for node in ancestors
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ),
        None,
    )
    site = parents[literals[0]]
    if relative_path == "tldw_chatbook/UI/LLM_Management_Window.py":
        expected = ast.parse(
            'app_config.get("llm_management", {}).get("model_download_dir")',
            mode="eval",
        ).body
        assert ast.dump(site) == ast.dump(expected)
        assert owner is not None and owner.name == "_mount_deferred_views"
        return site
    assert isinstance(site, ast.Tuple)
    expected_row = ("llm_management", "model_download_dir")
    if relative_path.endswith("/inventory.py"):
        expected_row += ("external.models",)
    assert ast.literal_eval(site) == expected_row
    if relative_path.endswith("/config_adapter.py"):
        declaration = next(
            (node for node in ancestors if isinstance(node, ast.Assign)), None
        )
        assert declaration is not None and owner is None
        assert len(declaration.targets) == 1 and isinstance(
            declaration.targets[0], ast.Name
        )
        assert declaration.targets[0].id == "CONFIG_LOCATION_KEYS"
        assert isinstance(declaration.value, ast.BinOp) and isinstance(
            declaration.value.op, ast.Add
        )
        assert (
            isinstance(declaration.value.right, ast.Tuple)
            and site in declaration.value.right.elts
        )
    elif relative_path.endswith("/detached_layout.py"):
        assert owner is not None and owner.name == "produce_detached_archive"
        branch = next((node for node in ancestors if isinstance(node, ast.If)), None)
        loop = next((node for node in ancestors if isinstance(node, ast.For)), None)
        assert branch is not None and loop is not None
        assert ast.dump(loop.target) == ast.dump(
            ast.Name(id="location", ctx=ast.Store())
        )
        assert ast.dump(loop.iter) == ast.dump(
            ast.Name(id="CONFIG_LOCATION_KEYS", ctx=ast.Load())
        )
        assert isinstance(branch.test, ast.Compare) and len(branch.test.ops) == 1
        assert isinstance(branch.test.ops[0], ast.In) and isinstance(
            branch.test.left, ast.Name
        )
        assert (
            branch.test.left.id == "location"
            and site in branch.test.comparators[0].elts
        )
        assert (
            len(branch.body) == 1
            and isinstance(branch.body[0], ast.Continue)
            and not branch.orelse
        )
        prefix = ast.parse(
            'value = config_location(config, location)\nif not value:\n    continue\nkey = ".".join(location)'
        )
        assert loop.body[3] is branch
        assert ast.dump(ast.Module(body=loop.body[:3], type_ignores=[])) == ast.dump(
            prefix
        )
    else:
        assert relative_path == "tldw_chatbook/Backup_Recovery/inventory.py"
        assert owner is not None and owner.name == "discover"
        loop = next((node for node in ancestors if isinstance(node, ast.For)), None)
        assert (
            loop is not None
            and isinstance(loop.iter, ast.Tuple)
            and site in loop.iter.elts
        )
        assert ast.dump(loop.target) == ast.dump(
            ast.parse("for section, key, owner in ():\n    pass").body[0].target
        )
        expected = ast.parse(
            'raw = profile_paths.setting(config, section, key)\nif raw:\n    if not isinstance(raw, str):\n        raise ValueError("invalid_config_path")\n    declared.append(StorageItem(owner, storage_logical_id(context, owner), profile_paths.lexical_path(raw), "intentionally_excluded", ()))'
        )
        assert ast.dump(ast.Module(body=loop.body, type_ignores=[])) == ast.dump(
            expected
        )
    return site


def test_model_download_dir_is_only_config_and_installed_legacy_scan_wiring() -> None:
    """Pin Installed runtime wiring and exact inert recovery path-data roles."""
    # ADR-025 preserves external/legacy roots; ADR-126/244 inventories and remaps
    # their inert selectors. The packaged TOML default remains pinned below.
    installed = "tldw_chatbook/UI/LLM_Management_Window.py"
    assert set(_production_python_with("model_download_dir")) == {
        installed,
        *PASSIVE_MODEL_PATH_FILES,
    }
    for relative_path in (installed, *PASSIVE_MODEL_PATH_FILES):
        _assert_model_download_dir_role(
            relative_path, (ROOT / relative_path).read_text(encoding="utf-8")
        )


@pytest.mark.parametrize("relative_path", PASSIVE_MODEL_PATH_FILES)
def test_passive_model_path_cannot_become_a_runtime_accessor(
    relative_path: str,
) -> None:
    """A runtime lookup in any passive slot must fail the same role contract."""
    source = (ROOT / relative_path).read_text(encoding="utf-8")
    site = _assert_model_download_dir_role(relative_path, source)
    original = ast.get_source_segment(source, site)
    assert original is not None and source.count(original) == 1
    changed = source.replace(
        original, 'get_cli_setting("llm_management", "model_download_dir")', 1
    )
    with pytest.raises(AssertionError):
        _assert_model_download_dir_role(relative_path, changed)


def test_default_llm_management_config_only_keeps_installed_legacy_scan_root() -> None:
    """Keep only the Installed legacy scan root in default Models config."""
    assert DEFAULT_CONFIG_FROM_TOML["llm_management"] == {
        "model_download_dir": "~/Downloads/tldw_models"
    }
    config_source = (
        PRODUCTION_ROOT / "Config_Files" / "default_config.toml"
    ).read_text(encoding="utf-8")
    assert (
        'model_download_dir = "~/Downloads/tldw_models"'
        "  # Legacy read-only scan root for Installed models"
    ) in config_source
