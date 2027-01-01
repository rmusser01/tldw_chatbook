"""Individual local file decisions on the Settings permissions canvas."""

from textual.containers import Vertical
from textual.message import Message
from textual.widgets import Button, Static


class ReadApprovalList(Vertical):
    """Keep each remove button tied to the immutable grant id."""

    class ReadApprovalRemovalRequested(Message, namespace="mcp_permissions_mode"):
        def __init__(self, grant_id: str) -> None:
            super().__init__()
            self.grant_id = grant_id

    def __init__(self) -> None:
        super().__init__(id="mcp-perm-read-approvals", classes="w-fill h-auto")
        self._read_rows: tuple[tuple[str, str], ...] = ()
        self.display = False

    async def show_read_approvals(self, rows: tuple[tuple[str, str], ...]) -> None:
        """Render independent grants without remounting unchanged controls."""
        if rows == self._read_rows:
            return
        await self.remove_children()
        if rows:
            widgets: list[Static | Button] = [
                Static(
                    "Saved file reads · All profiles\n"
                    "Off pauses these approvals. Switch back to Ask to use them again. "
                    "Removal affects future reads only. It does not erase existing history "
                    "or summaries.",
                    markup=False,
                )
            ]
            for grant_id, description in rows:
                widgets.extend(
                    (
                        Static(description, markup=False),
                        Button(
                            "Remove approval",
                            id=f"mcp-remove-read-{grant_id}",
                            classes="console-action-secondary",
                            compact=True,
                        ),
                    )
                )
            await self.mount(*widgets)
        self._read_rows = rows
        self.display = bool(rows)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        if button_id.startswith("mcp-remove-read-"):
            event.stop()
            self.post_message(
                self.ReadApprovalRemovalRequested(
                    button_id.removeprefix("mcp-remove-read-")
                )
            )
