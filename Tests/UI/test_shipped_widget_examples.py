"""Exercise the shipped examples with the widgets they expose to users."""

from pathlib import Path

import pytest
from textual.widgets import Button, Input, Label, Static


@pytest.mark.asyncio
async def test_vendored_picker_demos_open_and_save(tmp_path, monkeypatch):
    from tldw_chatbook.Third_Party.textual_fspicker.__main__ import TestApp
    from tldw_chatbook.Third_Party.textual_fspicker.example_enhanced import EnhancedFilePickerExample
    from tldw_chatbook.Third_Party.textual_fspicker import FileOpen, FileSave
    from tldw_chatbook.Third_Party.textual_fspicker.base_dialog import InputBar
    from tldw_chatbook.Third_Party.textual_fspicker.parts.directory_navigation import DirectoryNavigation

    monkeypatch.chdir(tmp_path)
    for app in (TestApp(), EnhancedFilePickerExample()):
        async with app.run_test(size=(100, 42)) as pilot:
            app.query_one("#open", Button).press()
            await pilot.pause()
            assert isinstance(app.screen, FileOpen)
            navigation = app.screen.query_one(DirectoryNavigation)
            assert navigation.file_filter(Path("keep.py"))
            assert not navigation.file_filter(Path("skip.txt"))
            await app.pop_screen()
            if isinstance(app, EnhancedFilePickerExample):
                app.query_one("#save", Button).press()
                await pilot.pause()
                assert isinstance(app.screen, FileSave)
                name = app.screen.query_one(InputBar).query_one(Input)
                assert name.value == "example.txt"
                name.focus()
                await pilot.press("enter")
                await pilot.pause()
                assert str(tmp_path / "example.txt") in str(app.query_one("#result", Label).content)


@pytest.mark.asyncio
async def test_standalone_pet_demo_accepts_an_interaction():
    from tldw_chatbook.Widgets.Tamagotchi.examples.simple_tamagotchi import SimpleTamagotchiApp
    from tldw_chatbook.Widgets.Tamagotchi import Tamagotchi

    app = SimpleTamagotchiApp()
    async with app.run_test(size=(100, 42)) as pilot:
        assert app.query_one("#main-pet", Tamagotchi).pet_name == "Pixel"
        app.query_one("#feed-btn", Button).press()
        await pilot.pause()
        assert "Pixel:" in str(app.query_one("#status", Static).content)


@pytest.mark.parametrize(
    ("rel_path", "class_name"),
    [
        ("tldw_chatbook/Third_Party/textual_fspicker/example_enhanced.py", "EnhancedFilePickerExample"),
        ("tldw_chatbook/Widgets/Tamagotchi/examples/simple_tamagotchi.py", "SimpleTamagotchiApp"),
    ],
)
def test_direct_script_examples_bootstrap_repo_root_without_package(
    rel_path: str,
    class_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / rel_path
    # Simulate direct script execution where only the script directory is on sys.path
    # and __package__ is empty.
    clean_sys_path = [
        entry
        for entry in sys.path
        if Path(entry).resolve() != repo_root
    ]
    clean_sys_path.insert(0, str(script_path.parent))
    monkeypatch.setattr(sys, "path", clean_sys_path)

    spec = importlib.util.spec_from_file_location("_direct_example_probe", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__package__ = ""
    spec.loader.exec_module(module)

    assert hasattr(module, class_name)
    assert sys.path.count(str(repo_root)) == 1

    # Re-executing with repo_root already on sys.path must not insert duplicates.
    spec.loader.exec_module(module)
    assert sys.path.count(str(repo_root)) == 1
