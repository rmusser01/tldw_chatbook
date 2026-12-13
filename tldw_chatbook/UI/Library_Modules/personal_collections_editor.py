"""Local personal collection editor and witnessed legacy import review."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Button, Input, OptionList, Static, TextArea

from ...DB.base_db import operation_owned_connection
from ...Library.personal_collections import (
    PersonalCollectionChanged,
    personal_collections_for_app,
)
from ...Sync_Interop.personal_collection_contract import (
    MEMBER_DOMAINS,
    new_member,
    new_record,
)
from ...Widgets.modal_dismissal import SafeModalDismissMixin

_PAGE_SIZE = 25


def _member_label(member: dict) -> str:
    target = member["target"]
    reference = f"{target['domain']} · {target['object']}" if target else "Unresolved"
    pending = " · Ready to link" if member.get("will_link") else ""
    return f"{member['title'] or 'Untitled member'} · {member['source_type']} · {reference}{pending}"


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _button(
    label: str, name: str, *, disabled: bool = False, primary: bool = False
) -> Button:
    return Button(
        label,
        id=f"pc-{name}",
        compact=True,
        disabled=disabled,
        variant="primary" if primary else "default",
    )


class PersonalCollectionsEditor(SafeModalDismissMixin, ModalScreen[None]):
    """Edit whole collection revisions and commit a reviewed local import."""

    BINDINGS = [("escape", "request_safe_cancel", "Back")]
    SAFE_MODAL_CONTENT = "#pc-dialog"

    def __init__(
        self, app_instance: Any, run_service: Callable[..., Awaitable[Any]]
    ) -> None:
        super().__init__()
        self._app_instance = app_instance
        self._run_service = run_service
        self._owner = None
        self._offset = 0
        self._previous_offsets: list[int] = []
        self._total = 0
        self._items: list[dict] = []
        self._selected_id: str | None = None
        self._base: dict | None = None
        self._members: list[dict] = []
        self._review: dict | None = None
        self._review_index = 0
        self._mode = "browse"
        self._notice = "Loading personal collections…"
        self._busy = False
        self._stale = False

    def compose(self) -> ComposeResult:
        with Vertical(id="pc-dialog"):
            yield Static(
                {
                    "browse": "Personal collections",
                    "edit": "Edit personal collection"
                    if self._base
                    else "New personal collection",
                    "review": "Review legacy import",
                }[self._mode],
                classes="dialog-title",
            )
            with VerticalScroll(id="pc-body"):
                if self._mode == "edit":
                    yield from self._compose_editor()
                elif self._mode == "review":
                    yield from self._compose_review()
                else:
                    yield from self._compose_browser()
            yield Static(self._notice, id="pc-status", markup=False, classes="h-auto")
            with Horizontal(classes="ds-toolbar"):
                if self._mode == "edit":
                    yield _button(
                        "Save collection", "save", primary=True, disabled=self._stale
                    )
                    if self._stale:
                        yield _button("Reload latest", "reload")
                    yield _button("Discard edits", "cancel-edit")
                elif self._mode == "review":
                    rows = self._review["collections"]
                    available = sum(row["status"] == "available" for row in rows)
                    links = sum(row["linkable"] for row in rows)
                    label = f"Import {available}" if available else ""
                    if links:
                        label = (
                            f"{label} · Link {links}"
                            if label
                            else f"Link {_count(links, 'reference')}"
                        )
                    yield _button(
                        label or "Import",
                        "confirm-import",
                        primary=True,
                        disabled=not (available or links),
                    )
                    yield _button("Cancel", "cancel-import")
                else:
                    yield _button("Close", "close")

    def _compose_browser(self) -> ComposeResult:
        with Horizontal(classes="ds-toolbar"):
            yield _button("New collection", "new", primary=True)
            yield _button("Review legacy import…", "review")
        listing = OptionList(
            *(
                Content(
                    f"{r['record']['name']} · {'Archived · ' if r['record']['archived'] else ''}"
                    f"{_count(len(r['record']['members']), 'member')}"
                )
                for r in self._items
            ),
            id="pc-list",
        )
        listing.highlighted = next(
            (i for i, r in enumerate(self._items) if r["id"] == self._selected_id), None
        )
        yield listing
        selected = self._selected()
        with Horizontal(classes="ds-toolbar"):
            yield _button("Edit selected", "edit", disabled=selected is None)
            yield _button(
                "Restore" if selected and selected["record"]["archived"] else "Archive",
                "archive",
                disabled=selected is None,
            )
            yield _button("Refresh", "refresh")
        if self._items:
            yield Static(
                f"{self._offset + 1}–{self._offset + len(self._items)} of {self._total}",
                classes="h-auto",
            )
        elif self._notice != "Loading personal collections…":
            yield Static("No personal collections on this page.", classes="h-auto")
        more = bool(self._items) and self._offset + len(self._items) < self._total
        if more or self._offset:
            with Horizontal(classes="ds-toolbar"):
                yield _button("Previous page", "previous", disabled=self._offset == 0)
                yield _button(
                    "Next page",
                    "next",
                    disabled=not more,
                )

    def _compose_editor(self) -> ComposeResult:
        record = self._base["record"] if self._base else {}
        yield Static("Name", classes="form-label")
        yield Input(value=record.get("name", ""), id="pc-name", classes="form-input")
        yield Static("Description", classes="form-label")
        yield TextArea(record.get("description", ""), id="pc-description")
        yield Static("Members in order", classes="form-label")
        yield OptionList(
            *(Content(_member_label(m)) for m in self._members), id="pc-members"
        )
        with Horizontal(classes="ds-toolbar"):
            yield _button("Move up", "up")
            yield _button("Move down", "down")
            yield _button("Remove member", "remove")
        yield Static("Member label", classes="form-label")
        yield Input(id="pc-label", classes="form-input")
        yield Static("Source type", classes="form-label")
        yield Input(
            value="note",
            placeholder="note, media, conversation, bookmark, or another type",
            id="pc-type",
            classes="form-input",
        )
        yield Static(
            "Portable object ID in your personal home (optional)", classes="form-label"
        )
        yield Input(id="pc-target", classes="form-input")
        yield _button("Add member", "add")

    def _compose_review(self) -> ComposeResult:
        rows = self._review["collections"]
        yield Static(
            "Review the copies and any new links below. Originals stay available in legacy recovery.",
            classes="h-auto",
        )
        if not rows:
            yield Static(
                "No legacy collections to import.", id="pc-preview", classes="h-auto"
            )
            return
        row = rows[self._review_index]
        status = {
            "available": "Ready to import",
            "imported": "Already imported",
            "unsupported": "Available in legacy recovery only",
        }[row["status"]]
        text = [
            f"Collection {self._review_index + 1} of {len(rows)}",
            f"{row['name']} · {'Archived' if row['archived'] else 'Active'} · {status}",
            row["description"],
            f"{_count(len(row['members']), 'member')} · {row['unresolved']} unresolved",
            *(
                [f"{_count(row['linkable'], 'reference')} ready to link"]
                if row["linkable"]
                else []
            ),
            *(_member_label(m) for m in row["members"]),
        ]
        with Horizontal(classes="ds-toolbar"):
            yield _button(
                "Previous collection", "review-prev", disabled=self._review_index == 0
            )
            yield _button(
                "Next collection",
                "review-next",
                disabled=self._review_index + 1 == len(rows),
            )
        yield Static("\n".join(text), id="pc-preview", classes="h-auto", markup=False)

    async def _call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        def invoke() -> Any:
            if self._owner is None:
                self._owner = personal_collections_for_app(self._app_instance)
            with operation_owned_connection(self._owner.db):
                return getattr(self._owner, name)(*args, **kwargs)

        return await self._run_service(invoke)

    def _selected(self) -> dict | None:
        return next((r for r in self._items if r["id"] == self._selected_id), None)

    def _status(self, notice: str) -> None:
        self._notice = notice
        self.query_one("#pc-status", Static).update(notice)

    async def _browse(self, notice: str = "", *, offset: int | None = None) -> None:
        offset = self._offset if offset is None else offset
        page = await self._call("list_page", limit=_PAGE_SIZE, offset=offset)
        self._offset = offset
        self._items, self._total = page["items"], page["total"]
        await self._show_list(notice)

    async def _show_list(self, notice: str = "") -> None:
        self._review = self._base = None
        self._members = []
        self._mode, self._notice = "browse", notice
        await self.recompose()

    async def on_mount(self) -> None:
        try:
            await self._browse()
        except Exception:
            self._status("Couldn’t load personal collections. Choose Refresh to retry.")

    async def _edit(self, row: dict | None) -> None:
        self._base = None if row is None else await self._call("get", row["id"])
        if row is not None and self._base is None:
            await self._browse("This collection is no longer available.")
            return
        self._members = list(self._base["record"]["members"]) if self._base else []
        self._mode, self._notice, self._stale = "edit", "", False
        await self.recompose()
        if self.is_mounted:
            self.query_one("#pc-name").focus()

    @on(OptionList.OptionHighlighted, "#pc-list")
    def select_collection(self, event: OptionList.OptionHighlighted) -> None:
        if not event.option_list.is_attached or not 0 <= event.option_index < len(
            self._items
        ):
            return
        row = self._items[event.option_index]
        self._selected_id = row["id"]
        self.query_one("#pc-edit", Button).disabled = False
        archive = self.query_one("#pc-archive", Button)
        archive.disabled = False
        archive.label = "Restore" if row["record"]["archived"] else "Archive"

    def _change_members(self, action: str) -> None:
        listing = self.query_one("#pc-members", OptionList)
        index = listing.highlighted
        if action == "add":
            kind = self.query_one("#pc-type", Input).value.strip()
            label = self.query_one("#pc-label", Input)
            object_id = self.query_one("#pc-target", Input)
            target = None
            if object_id.value.strip():
                domain = MEMBER_DOMAINS.get(kind.casefold())
                if domain is None:
                    raise ValueError(
                        "Use note, media, conversation, or bookmark for a portable reference."
                    )
                target = {"domain": domain, "object": object_id.value.strip()}
            if not label.value.strip():
                raise ValueError("Enter a member label.")
            self._members.append(new_member(kind, label.value, target))
            index = len(self._members) - 1
            label.value = object_id.value = ""
        elif index is None:
            self._status("Select a member first.")
            return
        elif action == "remove":
            self._members.pop(index)
            index = min(index, len(self._members) - 1) if self._members else None
        else:
            position = index + (-1 if action == "up" else 1)
            if not 0 <= position < len(self._members):
                return
            self._members.insert(position, self._members.pop(index))
            index = position
        listing.clear_options().add_options(
            Content(_member_label(m)) for m in self._members
        )
        listing.highlighted = index
        self._status("Save collection to keep your changes.")

    async def _save(self) -> None:
        if (
            self.query_one("#pc-label", Input).value
            or self.query_one("#pc-target", Input).value
        ):
            self._status("Add the pending member or clear its fields before saving.")
            return
        name = self.query_one("#pc-name", Input).value
        description = self.query_one("#pc-description", TextArea).text
        if self._base:
            record = {
                **self._base["record"],
                "name": name,
                "description": description,
                "members": self._members,
            }
            saved = await self._call(
                "replace", self._base["id"], self._base["revision"], record
            )
        else:
            saved = await self._call(
                "create", {**new_record(name, description), "members": self._members}
            )
        self._selected_id = saved["id"]
        self._base = saved
        await self._browse("Collection saved.")

    async def _preview(self, notice: str = "") -> None:
        self._review = await self._call("preview_legacy")
        self._mode, self._review_index, self._notice = "review", 0, notice
        await self.recompose()

    async def _act(self, action: str) -> None:
        row = self._selected()
        if action == "new":
            await self._edit(None)
        elif action == "edit" and row:
            await self._edit(row)
        elif action == "reload" and self._base:
            await self._edit(self._base)
        elif action in {"up", "down", "remove", "add"}:
            self._change_members(action)
        elif action == "save":
            await self._save()
        elif action == "archive" and row:
            await self._call(
                "replace",
                row["id"],
                row["revision"],
                {**row["record"], "archived": not row["record"]["archived"]},
            )
            await self._browse(
                "Collection restored."
                if row["record"]["archived"]
                else "Collection archived."
            )
        elif action == "review":
            await self._preview()
        elif action in {"review-prev", "review-next"}:
            self._review_index += -1 if action == "review-prev" else 1
            await self.recompose()
        elif action == "confirm-import":
            try:
                result = await self._call("import_legacy", self._review["witness"])
            except PersonalCollectionChanged:
                await self._preview(
                    "The legacy collections changed. Review the updated preview before importing."
                )
            else:
                await self._browse(
                    f"Imported {_count(result['imported'], 'collection')}. "
                    f"Linked {_count(result['linked'], 'reference')}. "
                    f"{result['already_imported']} previously imported. "
                    f"{result['unsupported']} available in legacy recovery only."
                )
        elif action == "next":
            old = self._offset
            await self._browse(offset=old + len(self._items))
            self._previous_offsets.append(old)
        elif action == "previous" and self._previous_offsets:
            await self._browse(offset=self._previous_offsets[-1])
            self._previous_offsets.pop()
        elif action == "refresh":
            await self._browse()
        elif action in {"cancel-edit", "cancel-import"}:
            await self._show_list()
        elif action == "close":
            self.dismiss_safe_once(None)

    @on(Button.Pressed)
    async def handle_action(self, event: Button.Pressed) -> None:
        event.stop()
        if self._busy or not event.button.is_attached or not event.button.id:
            return
        self._busy = True
        try:
            await self._act(event.button.id.removeprefix("pc-"))
        except PersonalCollectionChanged:
            if not self.is_mounted:
                return
            if self._mode == "edit":
                self._stale = True
                self.query_one("#pc-save", Button).disabled = True
                if not self.query("#pc-reload"):
                    toolbar = self.query_one("#pc-save").parent
                    await toolbar.mount(
                        _button("Reload latest", "reload"), before="#pc-cancel-edit"
                    )
                self._status(
                    "Another edit was saved. Your draft is here. Reload the latest version to continue."
                )
            else:
                self._status("Another edit was saved. Refresh before trying again.")
        except ValueError as error:
            self._status(str(error))
        except Exception:
            self._status("Couldn’t finish this action. Try again.")
        finally:
            self._busy = False

    async def _perform_safe_cancel(self, *, source: str) -> None:
        if self._busy:
            return
        if self._mode == "edit":
            self._status("Save collection or choose Discard edits.")
        elif self._mode == "review":
            await self._show_list()
        else:
            await super()._perform_safe_cancel(source=source)

    async def confirm_quit(self) -> bool:
        """Protect an in-flight collection action or unsaved collection edits on Ctrl+Q."""
        if self._busy:
            from ...Widgets.quit_while_working import refuse_quit_while_working

            return await refuse_quit_while_working(
                self, "Personal collections is still working."
            )
        if self._mode != "edit":
            return True
        from ...Widgets.confirmation_dialog import confirm_quit_discarding_edits

        return await confirm_quit_discarding_edits(
            self, "Quitting discards unsaved personal collection edits."
        )
