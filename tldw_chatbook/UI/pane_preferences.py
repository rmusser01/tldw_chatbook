"""Keep pane preference writes in gesture order across screen lifetimes."""

import asyncio
from collections.abc import Callable

from textual.app import App


SavePreference = Callable[[str, str, bool], bool]


class PanePreferenceWriter:
    """Serialize each screen's disk writes on the application event loop."""

    def __init__(self, app: App) -> None:
        self.app = app
        self._pending: dict[tuple[str, str], tuple[bool, SavePreference]] = {}
        self._task: asyncio.Task[None] | None = None

    def submit(self, section: str, key: str, value: bool, save: SavePreference) -> None:
        """Coalesce pending gestures for the same key behind the active write."""
        self._pending[section, key] = value, save
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._drain())

    async def _drain(self) -> None:
        while self._pending:
            section, key = next(iter(self._pending))
            value, save = self._pending.pop((section, key))
            try:
                saved = await asyncio.to_thread(save, section, key, value)
            except Exception:
                saved = False
            if not saved:
                try:
                    self.app.notify(
                        "Pane preference could not be saved.", severity="warning"
                    )
                except Exception:
                    pass

    async def flush(self) -> None:
        while self._task is not None and not self._task.done():
            await asyncio.shield(self._task)

    async def flush_for_shutdown(self) -> bool:
        try:
            await self.flush()
            return False
        except asyncio.CancelledError:
            return True


def pane_preference_writer(app: App) -> PanePreferenceWriter:
    """The application owns pending saves even after the originating screen closes."""
    writer = vars(app).get("_pane_preference_writer")
    if writer is None:
        writer = PanePreferenceWriter(app)
        app._pane_preference_writer = writer
    return writer
