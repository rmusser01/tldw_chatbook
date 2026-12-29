"""Chapter titles and export toasts must show their text as written.

``[/b]`` in a title raised ``MarkupError`` in the chapter table, and ``[draft]``
was taken for a style and vanished.
"""

import pytest
from textual.app import App
from textual.widgets import DataTable, Input

from tldw_chatbook.TTS.audiobook_generator import Chapter
from tldw_chatbook.UI.STTS_Window import AudioBookGenerationWidget
from tldw_chatbook.Widgets.TTS.chapter_editor_widget import ChapterEditorWidget

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


class _Host(App[None]):
    def __init__(self, widget):
        super().__init__()
        self.widget = widget

    def compose(self):
        yield self.widget


async def test_chapter_table_shows_titles_as_written():
    editor = ChapterEditorWidget()
    async with _Host(editor).run_test(size=(160, 60)) as pilot:

        table = editor.query_one("#chapter-table", DataTable)

        async def row(number):
            await pilot.pause()
            await pilot.pause()
            return table.render_line(number).text

        editor.set_chapters(
            [
                Chapter(
                    number=number,
                    title=title,
                    content="Some text.",
                    start_position=0,
                    end_position=0,
                )
                for number, title in ((1, "[/b] Intro [draft]"), (2, "Second"))
            ]
        )
        assert "[/b] Intro [draft]" in await row(1)

        editor.selected_chapter_index = 1
        await pilot.pause()
        editor.query_one("#chapter-title-input", Input).value = "[/i] New [note]"
        assert "[/i] New [note]" in await row(2)
        # Delete, Split and Merge act on this chapter, so it stays highlighted.
        assert table.cursor_row == 1


async def test_export_toasts_show_names_and_errors_as_written(tmp_path):
    pane = AudioBookGenerationWidget()
    app = _Host(pane)
    async with app.run_test(size=(160, 48), notifications=True) as pilot:
        pane.generated_audiobook_path = tmp_path / "book.wav"
        pane.generated_audiobook_path.write_bytes(b"RIFF")
        pane._handle_export_location(str(tmp_path / "[draft] book.wav"))
        pane._handle_export_location(str(tmp_path / "[gone]" / "book.wav"))
        await pilot.pause()
        toasts = "\n".join(str(toast.render()) for toast in app.screen.query("Toast"))
    assert "[draft] book.wav" in toasts
    assert "[Errno 2]" in toasts
    assert "[gone]" in toasts
