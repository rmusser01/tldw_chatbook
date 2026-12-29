"""THROWAWAY dev panel (Phase 1) for the image-generation feature.

Proves the backend engine (`Image_Generation.worker` + `.listing`) end to end
from inside the Textual app: pick a configured backend, type a prompt, hit
Generate, see the image. Replaced by the real chat card in Phase 2 -- this
screen persists nothing and is reachable only via the command palette.

Renders the generated image with the low-level `rich_pixels`/PIL primitives
directly (NOT the Console transcript/attachment rendering path), since this
panel has no message list to attach an image to.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger
from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.css.query import QueryError
from textual.widgets import Button, Input, Label, Select, Static, TextArea
from textual.worker import Worker, get_current_worker

from ..Navigation.base_app_screen import BaseAppScreen
from ...Image_Generation.exceptions import friendly_image_generation_error
from ...Image_Generation.worker import build_request, run_generation
from ...Image_Generation.listing import list_image_models_for_catalog
from tldw_chatbook.Widgets.status_line import set_status_line

if TYPE_CHECKING:
    from tldw_chatbook.app import TldwCli


class ImageGenDemoScreen(BaseAppScreen):
    """Throwaway proof-of-life panel for the image-generation backends."""

    BUNDLED_CSS = """
    ImageGenDemoScreen #imagegen-demo {
        width: $ds-width-full;
        height: $ds-height-fill;
        padding: $ds-space-0 $ds-space-1;
    }

    ImageGenDemoScreen .imagegen-demo-label {
        color: $ds-text-muted;
    }

    ImageGenDemoScreen #imagegen-prompt {
        height: $ds-size-3;
        min-height: $ds-size-3;
    }

    ImageGenDemoScreen #imagegen-negative {
        height: $ds-size-2;
        min-height: $ds-size-2;
    }

    ImageGenDemoScreen #imagegen-status {
        height: $ds-height-auto;
        margin-top: $ds-space-1;
    }

    ImageGenDemoScreen #imagegen-image {
        height: $ds-height-auto;
        min-height: $ds-size-12;
        margin-top: $ds-space-1;
    }

    ImageGenDemoScreen #imagegen-meta {
        height: $ds-height-auto;
        color: $ds-text-muted;
        margin-top: $ds-space-1;
    }
    """

    BINDINGS = [
        *BaseAppScreen.BINDINGS,
        Binding("escape", "pop_screen", "Close", show=False),
    ]

    _DEMO_SHORTCUTS: tuple[tuple[str, str], ...] = (
        ("Esc", "close"),
    )

    _PANE_FOCUS_ORDER: tuple[str, ...] = (
        "#imagegen-backend",
        "#imagegen-prompt",
        "#imagegen-negative",
        "#imagegen-seed",
        "#imagegen-generate",
    )

    def __init__(self, app_instance: "TldwCli", **kwargs):
        super().__init__(app_instance, "imagegen_demo", **kwargs)

    def compose_content(self) -> ComposeResult:
        with VerticalScroll(id="imagegen-demo"):
            yield Label("Image Gen (dev) — quick generation test panel")
            yield Label("Backend", classes="imagegen-demo-label")
            opts = [
                (
                    f"{entry['name']}{'' if entry.get('is_configured') else '  (not configured)'}",
                    entry["name"],
                )
                for entry in list_image_models_for_catalog()
            ]
            if opts:
                # Pre-select the first entry so the panel is generate-ready
                # without an extra manual pick -- a one-backend-at-a-time proof
                # surface, not a form the user is expected to leave blank.
                yield Select(
                    opts,
                    id="imagegen-backend",
                    value=opts[0][1],
                    allow_blank=False,
                    compact=True,
                )
            else:
                # No enabled backends: a placeholder with a sentinel value.
                # Generate no-ops with a clear message (see on_button_pressed),
                # rather than the old contradictory blank-value/allow_blank=False
                # state that guaranteed a failed generation.
                yield Select(
                    [("(no backends enabled)", "none")],
                    id="imagegen-backend",
                    value="none",
                    allow_blank=False,
                    compact=True,
                )
            yield Label("Prompt", classes="imagegen-demo-label")
            yield TextArea(
                id="imagegen-prompt",
                placeholder="Describe the image to generate…",
            )
            yield Label("Negative prompt (optional)", classes="imagegen-demo-label")
            yield TextArea(
                id="imagegen-negative",
                placeholder="Elements to exclude (optional)…",
            )
            yield Label("Seed", classes="imagegen-demo-label")
            yield Input(placeholder="seed (blank = -1)", id="imagegen-seed")
            yield Button("Generate", id="imagegen-generate", variant="primary")
            yield Static(id="imagegen-status", markup=False)
            yield Static(id="imagegen-image")
            yield Static(id="imagegen-meta", markup=False)

    def on_mount(self) -> None:
        self.register_footer_shortcuts(
            source="imagegen_demo", shortcuts=self._DEMO_SHORTCUTS
        )
        try:
            self.query_one("#imagegen-prompt", TextArea).focus()
        except QueryError:
            pass

    def action_pop_screen(self) -> None:
        """Close the demo panel and return to the previous screen."""
        if len(self.app.screen_stack) > 1:
            self.app.pop_screen()

    def action_focus_next_workbench_pane(self) -> None:
        """Cycle F6 focus across the demo screen's primary controls."""
        focused_id = f"#{self.focused.id}" if getattr(self.focused, "id", None) else None
        order = self._PANE_FOCUS_ORDER
        start = (order.index(focused_id) + 1) % len(order) if focused_id in order else 0
        for offset in range(len(order)):
            selector = order[(start + offset) % len(order)]
            try:
                target = self.query_one(selector)
            except QueryError:
                continue
            target.focus()
            return

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id != "imagegen-generate":
            return
        # Read all inputs on the main (UI) thread, then hand them to the
        # worker -- query_one() is not thread-safe against the DOM.
        backend = self.query_one("#imagegen-backend", Select).value
        if not backend or backend == "none":
            self._set_status(
                "No backend enabled — set [image_generation].enabled_backends in config."
            )
            return
        prompt = self.query_one("#imagegen-prompt", TextArea).text
        negative = self.query_one("#imagegen-negative", TextArea).text or None
        seed_raw = self.query_one("#imagegen-seed", Input).value.strip()
        try:
            seed = int(seed_raw)
        except ValueError:
            seed = -1
        self._set_status("Generating…")
        self._generate(backend, prompt, negative, seed)

    def _set_status(self, message: str) -> None:
        """Update the status line. UI-thread only (call via ``call_from_thread``
        from a worker)."""
        set_status_line(self, "#imagegen-status", message)

    @work(thread=True, exclusive=True, group="imagegen-demo")
    def _generate(self, backend, prompt, negative, seed) -> None:
        # Blocking generation on a worker thread; all DOM writes go through
        # call_from_thread(). Everything (incl. the render/decode step) stays
        # inside this try/except so no failure mode can crash the app --
        # @work defaults to exit_on_error=True.
        worker = get_current_worker()
        app = self.app
        try:
            req = build_request(
                backend=backend,
                prompt=prompt,
                negative_prompt=negative,
                seed=seed,
                image_format="png",
            )
            res = run_generation(req)  # blocking; we are in a worker thread
            # task-34935: decode/thumbnail/pixel conversion also run on the
            # worker thread; only the widget updates marshal to the loop.
            pixels, meta = self._decode_result(res, req)
            try:
                if app.is_running:
                    app.call_from_thread(self._publish_generation, worker, pixels, meta)
            except RuntimeError:
                pass
        except Exception as exc:  # surface any failure (incl. render/decode) as status
            logger.warning("Image Gen (dev) generation failed: {}", exc)
            friendly = friendly_image_generation_error(str(backend), exc)
            error_text = friendly if friendly is not None else f"Error: {exc}"
            # Marshal the DOM write onto the UI thread -- query_one() must not
            # run on the worker thread.
            try:
                if app.is_running:
                    app.call_from_thread(
                        self._publish_generation, worker, error=error_text
                    )
            except RuntimeError:
                pass

    def _publish_generation(
        self, worker: Worker, pixels=None, meta: str = "", *, error: str | None = None
    ) -> None:
        """Publish only while the originating worker and screen are still live."""
        # Exclusive workers cancel predecessors, but their threads (and queued
        # UI callbacks) can outlive cancellation. Check at the actual DOM write.
        if worker.is_cancelled or self._pruning or not self.is_attached:
            return
        if error is not None:
            self._set_status(error)
        else:
            self._apply_result(pixels, meta)

    def _decode_result(self, res, req):
        """Decode + downscale + pixel-convert on the worker thread (TASK-34935).

        Kept inside the worker's try/except: a decode failure surfaces as
        the same status error as a generation failure.
        """
        from rich_pixels import Pixels
        from PIL import Image as PILImage
        import io

        img = PILImage.open(io.BytesIO(res.content))
        img.thumbnail((80, 40))
        meta = (
            f"backend={req.backend} format={res.content_type} bytes={res.bytes_len} "
            f"seed={req.seed} prompt={req.prompt!r}"
        )
        return Pixels.from_image(img), meta

    def _apply_result(self, pixels, meta: str) -> None:
        # UI-thread half: widget updates only.
        self.query_one("#imagegen-status", Static).update("Done")
        self.query_one("#imagegen-image", Static).update(pixels)
        self.query_one("#imagegen-meta", Static).update(meta)
