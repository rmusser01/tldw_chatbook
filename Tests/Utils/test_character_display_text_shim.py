"""The display-text sanitizer has one import path, ``Utils.character_display_text``.

TASK-36944.6 left a star re-export at ``UI.character_display_text`` for branches
written against the old path; TASK-38723 deleted it once nothing imported it.
"""

from importlib import import_module

import pytest


def test_old_ui_import_path_is_gone() -> None:
    with pytest.raises(ModuleNotFoundError):
        import_module("tldw_chatbook.UI.character_display_text")
    assert import_module("tldw_chatbook.Utils.character_display_text").__all__
