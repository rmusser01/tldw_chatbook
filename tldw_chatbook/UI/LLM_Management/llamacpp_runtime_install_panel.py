"""Show reviewed llama.cpp releases and run installs on explicit request."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
from threading import Event

from textual import on
from textual.containers import Horizontal
from textual.widgets import Button, Collapsible, Select, Static

from tldw_chatbook.LLM_Management.llamacpp_runtime_bundle import ReleasePin
from tldw_chatbook.LLM_Management.llamacpp_runtime_install import (
    RuntimeInstallError,
    RuntimeInstaller,
)
from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
    RuntimeCatalog,
    RuntimeRegistryError,
    RuntimeRepository,
)
from tldw_chatbook.Utils.prune_safe_select import PruneSafeSelect, is_retired

_PHASES = frozenset(
    (
        "Verifying release",
        "Downloading",
        "Verifying archive",
        "Extracting",
        "Publishing",
    )
)
_VERIFIED = "Matches Chatbook’s pinned SHA-256"


class LlamaCppRuntimeInstallPanel(Collapsible):
    """Keep release consent and transfer status local to the mounted Lab."""

    def __init__(
        self,
        repository: RuntimeRepository,
        on_installed: Callable[[RuntimeCatalog], None],
    ) -> None:
        self._release = PruneSafeSelect(
            [],
            prompt="Choose a reviewed release",
            id="llamacpp-install-pin",
            classes="form-select",
            disabled=True,
        )
        self._details = Static(
            "Loading reviewed releases…", id="llamacpp-install-details", markup=False
        )
        self._start = Button(
            "Install release", id="llamacpp-install-start", disabled=True
        )
        self._cancel_button = Button(
            "Cancel install", id="llamacpp-install-cancel", disabled=True
        )
        self._cancel_button.display = False
        self._status = Static("", id="llamacpp-install-status", markup=False)
        super().__init__(
            self._release,
            self._details,
            Horizontal(self._start, self._cancel_button, classes="button-group"),
            self._status,
            title="Install release",
            collapsed=True,
            id="llamacpp-install-release",
        )
        self._repository = repository
        self._installer = RuntimeInstaller(repository)
        self._on_installed = on_installed
        self._releases: dict[str, ReleasePin] = {}
        self._presented_pin: ReleasePin | None = None
        self._cancel: Event | None = None

    def on_mount(self) -> None:
        self.run_worker(self._load_releases())

    def _in_view(self) -> bool:
        return (
            self.is_attached
            and self.screen is self.app.screen
            and all(node.display for node in self.ancestors_with_self)
        )

    async def _load_releases(self) -> None:
        try:
            pins = await asyncio.to_thread(self._installer.available_releases)
        except RuntimeInstallError as error:
            self._details.update(str(error))
            return
        with suppress(RuntimeRegistryError):
            await asyncio.to_thread(self._installer.recover_installs)
        if is_retired(self):
            return
        self._releases = {pin.pin_id: pin for pin in pins}
        self._release.set_options(
            (f"{pin.tag} · {pin.asset_name}", pin.pin_id) for pin in pins
        )
        self._release.disabled = not pins
        self._details.update(
            "" if pins else "No reviewed release is available for this platform."
        )

    @on(Select.Changed, "#llamacpp-install-pin")
    def _choose_release(self, event: Select.Changed) -> None:
        event.stop()
        if event.value != self._release.value or self._cancel is not None:
            return
        pin_id = self._release.selection
        pin = self._presented_pin = self._releases.get(pin_id) if pin_id else None
        self._start.label = "Install release"
        self._start.disabled = pin is None
        self._status.update("")
        if pin is not None:
            self._details.update(
                f"Release {pin.tag} from {pin.repository}\n"
                f"Build commit {pin.commit}\n"
                f"Release ID {pin.release_id} · Asset ID {pin.asset_id}\n"
                f"{pin.asset_name} · {pin.archive_size:,} bytes\n"
                f"macOS {pin.minimum_os}+ · {pin.architecture} · "
                f"{pin.backend.upper()} qualification candidate\n"
                "Verifies the pinned SHA-256 during install\n"
                "Publisher signature unverified · Model qualification pending"
            )
        elif self._releases:
            self._details.update("")

    @on(Button.Pressed, "#llamacpp-install-start")
    def _start_install(self, event: Button.Pressed) -> None:
        event.stop()
        pin = self._presented_pin
        if (
            pin is None
            or self._cancel is not None
            or self._release.selection != pin.pin_id
            or self.collapsed
            or not self._in_view()
        ):
            return
        cancel = self._cancel = Event()
        self._release.disabled = self._start.disabled = True
        self._cancel_button.display = True
        self._cancel_button.disabled = False
        self._status.update("Verifying release…")
        self.run_worker(self._install(pin, cancel))

    @on(Button.Pressed, "#llamacpp-install-cancel")
    def _cancel_install(self, event: Button.Pressed) -> None:
        event.stop()
        if self._cancel is not None and not self._cancel.is_set():
            self._cancel.set()
            self._cancel_button.disabled = True
            self._status.update("Cancelling installation…")

    def deactivate(self) -> None:
        """Signal cancellation and clear consent on departure from the Lab."""
        self._presented_pin = None
        if self._cancel is not None:
            self._cancel.set()
        if self.is_attached:
            self._release.clear()
            self._start.label = "Install release"
            self._start.disabled = True
            self._cancel_button.disabled = True
            self._cancel_button.display = False
            self._status.update("")
            if self._releases:
                self._details.update("")

    def on_unmount(self) -> None:
        self.deactivate()

    def _render_progress(
        self, cancel: Event, phase: str, done: int, total: int, percent: int
    ) -> None:
        if self._cancel is cancel and not cancel.is_set() and self._in_view():
            message = f"{phase}…"
            if phase == "Downloading" and total:
                message = f"Downloading · {done:,} / {total:,} bytes ({percent}%)"
            elif total:
                message = f"{phase} · {percent}%"
            self._status.update(message)

    async def _install(self, pin: ReleasePin, cancel: Event) -> None:
        loop = asyncio.get_running_loop()
        last_report: tuple[str, int] | None = None

        def progress(phase: str, done: int, total: int) -> None:
            nonlocal last_report
            if phase not in _PHASES or cancel.is_set():
                return
            percent = done * 100 // total if total else 0
            if last_report == (phase, percent):
                return
            last_report = (phase, percent)
            with suppress(RuntimeError):  # The view's event loop may have closed.
                loop.call_soon_threadsafe(
                    self._render_progress, cancel, phase, done, total, percent
                )

        installed = False
        notice = ""
        try:
            if cancel.is_set():
                notice = "Installation cancelled."
                return
            await asyncio.to_thread(
                self._installer.install_release, pin.pin_id, cancel, progress
            )
            installed = True
            notice = f"Installed · {_VERIFIED}\nSee Registered runtimes."
            if self._presented_pin is pin and self._in_view():
                catalog = await asyncio.to_thread(self._repository.load)
                if self._presented_pin is pin and self._in_view():
                    self._on_installed(catalog)
        except RuntimeInstallError as error:
            notice = str(error)
        except (OSError, RuntimeRegistryError):
            notice = (
                f"Installed · {_VERIFIED}\nReload Registered runtimes to see the bundle."
                if installed
                else "Runtime storage could not be accessed. Retry the installation."
            )
        finally:
            cancel.set()
            self._cancel = None
            if self.is_attached:
                self._release.disabled = False
                self._start.disabled = self._presented_pin is None
                self._cancel_button.disabled = True
                self._cancel_button.display = False
                if self._presented_pin is pin and self._in_view():
                    self._start.label = (
                        "Install release" if installed else "Retry install"
                    )
                    self._status.update(notice)
