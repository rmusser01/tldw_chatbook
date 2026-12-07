"""One-time source-space region selection; the caller owns settings authority."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Input, Select, Static

if TYPE_CHECKING:
    from textual.timer import Timer

from ...Character_Chat.portrait_compositing import (
    PixelRect,
    PortraitCompositionRecipe,
    _mask,
    _workspace,
    validate_recipe_geometry,
)
from ...Utils.mosaic_render import mosaic_contain_cell_size, mosaic_from_image
from ..modal_dismissal import SafeModalDismissMixin

REGIONS = (
    ("Image-left eye", "left_eye"),
    ("Image-right eye", "right_eye"),
    ("Mouth", "mouth"),
)
_REGION_LABELS = {key: label for label, key in REGIONS}
_REGION_SHORT_LABELS = {
    "left_eye": "Left eye",
    "right_eye": "Right eye",
    "mouth": "Mouth",
}
_PREVIEW_DEBOUNCE_SECONDS = 0.18


def _rects_overlap(a: PixelRect, b: PixelRect) -> bool:
    return (
        a.x < b.x + b.width
        and b.x < a.x + a.width
        and a.y < b.y + b.height
        and b.y < a.y + a.height
    )


def starter_rectangles(width: int, height: int) -> dict[str, PixelRect] | None:
    """Return non-overlapping starter face rectangles scaled to base dimensions."""
    if width < 6 or height < 6:
        return None
    eye_w = max(3, min(round(width * 0.22), width // 2))
    eye_h = max(3, min(round(height * 0.16), height // 2))
    if eye_h + 3 > height:
        eye_h = height - 3
    max_eye_y = height - eye_h - 3
    eye_y = min(max(0, round(height * 0.30)), max_eye_y)
    max_left_x = width - eye_w * 2
    left_x = min(max(0, round(width * 0.20)), max_left_x)
    right_x = max(left_x + eye_w, width - left_x - eye_w)
    right_x = min(right_x, width - eye_w)
    if right_x < left_x + eye_w:
        left_x = 0
        right_x = eye_w
    available_mouth_h = height - (eye_y + eye_h)
    mouth_h = max(3, min(round(height * 0.16), available_mouth_h))
    mouth_w = max(3, min(round(width * 0.30), width))
    mouth_x = max(0, min((width - mouth_w) // 2, width - mouth_w))
    mouth_y = max(eye_y + eye_h, round(height * 0.64))
    mouth_y = min(mouth_y, height - mouth_h)
    return {
        "left_eye": PixelRect(left_x, eye_y, eye_w, eye_h),
        "right_eye": PixelRect(right_x, eye_y, eye_w, eye_h),
        "mouth": PixelRect(mouth_x, mouth_y, mouth_w, mouth_h),
    }


@dataclass(frozen=True, slots=True)
class RegionTransform:
    """The exact centered mosaic grid, with source endpoints at its corner cells."""

    width: int
    height: int
    x: int
    y: int
    cols: int
    lines: int

    @classmethod
    def contain(cls, source: tuple[int, int], box: tuple[int, int]) -> RegionTransform:
        """Use the renderer's rounding and terminal-cell aspect, never image stretching."""
        cols, lines = mosaic_contain_cell_size(*source, *box)
        return cls(*source, (box[0] - cols) // 2, (box[1] - lines) // 2, cols, lines)

    def source_point(self, x: int, y: int) -> tuple[int, int] | None:
        """Reject letterboxing and map a selectable cell to a prepared-source pixel."""
        x, y = x - self.x, y - self.y
        if not (0 <= x < self.cols and 0 <= y < self.lines):
            return None
        return (
            round(x * (self.width - 1) / max(1, self.cols - 1)),
            round(y * (self.height - 1) / max(1, self.lines - 1)),
        )


def _render(
    base: bytes,
    recipe: PortraitCompositionRecipe | None,
    rectangles: dict[str, PixelRect],
    role: str,
    box: tuple[int, int],
    monochrome: bool,
) -> tuple[Text, Text, RegionTransform]:
    """Close all decoded pixels inside the shared reservation before returning text."""
    from PIL import ImageDraw

    with _workspace(base, 32) as (stack, image):
        transform = RegionTransform.contain(image.size, box)
        outlined = image.copy()
        stack.callback(outlined.close)
        draw = ImageDraw.Draw(outlined)
        for key, rect in rectangles.items():
            draw.rectangle(
                (rect.x, rect.y, rect.x + rect.width - 1, rect.y + rect.height - 1),
                outline="white",
                width=2 if key == role else 1,
            )
        mosaic = mosaic_from_image(outlined, *box, monochrome=monochrome)
        lines = mosaic.split("\n")
        for label, key in REGIONS:
            rect = rectangles.get(key)
            if rect is not None:
                x = min(transform.cols - 1, rect.x * transform.cols // image.width)
                y = min(transform.lines - 1, rect.y * transform.lines // image.height)
                line = lines[y]
                marker = {"left_eye": "L", "right_eye": "R", "mouth": "M"}[key]
                lines[y] = Text.assemble(
                    line[:x], (marker, "reverse bold"), line[x + 1 :]
                )
        overview = Text("\n" * transform.y)
        for index, line in enumerate(lines):
            if index:
                overview.append("\n")
            overview.append(" " * transform.x)
            overview.append_text(line)
        rect = rectangles.get(role)
        if rect is None:
            return (
                overview,
                Text("Select two corners or enter x, y, width and height."),
                transform,
            )
        bounds = (rect.x, rect.y, rect.x + rect.width, rect.y + rect.height)
        crop = image.crop(bounds)
        stack.callback(crop.close)
        detail = Text(
            f"Source crop: ({rect.x}, {rect.y}) · {rect.width}×{rect.height} pixels\n"
        )
        detail.append_text(mosaic_from_image(crop, *box, monochrome=monochrome))
        if recipe is not None:
            mask = _mask(recipe, eyes=role != "mouth", stack=stack)
            crop_mask = mask.crop(bounds)
            stack.callback(crop_mask.close)
            detail.append("\nFeather mask: dark = preserved; light = edited\n")
            detail.append_text(
                mosaic_from_image(crop_mask, *box, monochrome=monochrome)
            )
        else:
            detail.append(
                "\nComplete three valid, separate regions to preview the feather mask."
            )
        return overview, detail, transform


class _RegionSource(Static, can_focus=True):
    BINDINGS: ClassVar = [
        ("left", "nudge(-1, 0)", "Nudge left"),
        ("right", "nudge(1, 0)", "Nudge right"),
        ("up", "nudge(0, -1)", "Nudge up"),
        ("down", "nudge(0, 1)", "Nudge down"),
        ("shift+left", "nudge(-10, 0)", "Nudge left 10px"),
        ("shift+right", "nudge(10, 0)", "Nudge right 10px"),
        ("shift+up", "nudge(0, -10)", "Nudge up 10px"),
        ("shift+down", "nudge(0, 10)", "Nudge down 10px"),
    ]

    def action_nudge(self, dx: int, dy: int) -> None:
        self.screen.action_nudge(dx, dy)

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.focus()
        offset = event.get_content_offset(self)
        if offset is not None:
            self.screen.select_corner(offset.x, offset.y)


class PortraitRegionEditor(SafeModalDismissMixin, ModalScreen[bool]):
    """Edit three rectangles with explicit confirmation and an independently saved result."""

    SAFE_MODAL_CONTENT = "#portrait-regions-dialog"
    BINDINGS: ClassVar = [
        ("escape", "request_safe_cancel", "Cancel"),
        ("left", "nudge(-1, 0)", "Nudge left"),
        ("right", "nudge(1, 0)", "Nudge right"),
        ("up", "nudge(0, -1)", "Nudge up"),
        ("down", "nudge(0, 1)", "Nudge down"),
        ("shift+left", "nudge(-10, 0)", "Nudge left 10px"),
        ("shift+right", "nudge(10, 0)", "Nudge right 10px"),
        ("shift+up", "nudge(0, -10)", "Nudge up 10px"),
        ("shift+down", "nudge(0, 10)", "Nudge down 10px"),
    ]
    BUNDLED_CSS = """
    PortraitRegionEditor { align: center middle; }
    PortraitRegionEditor > .portrait-regions-dialog {
        width: $ds-inspector-modal-width; max-width: $ds-width-full;
        height: $ds-height-full; max-height: $ds-height-full;
        padding: $ds-space-inset $ds-space-section;
        background: $ds-surface-panel; border: tall $ds-action-focus;
    }
    PortraitRegionEditor .portrait-regions-body {
        width: $ds-width-full;
        height: $ds-height-fill;
        background: $ds-surface-panel;
    }
    PortraitRegionEditor .region-toolbar { height: $ds-height-auto; width: $ds-width-full; }
    PortraitRegionEditor .region-toolbar Select { width: $ds-width-fill; }
    PortraitRegionEditor .region-preset-button { width: $ds-width-auto; margin-left: $ds-space-inline; }
    PortraitRegionEditor .region-summary { height: $ds-height-auto; color: $ds-text-primary; }
    PortraitRegionEditor .region-copy { height: $ds-height-auto; color: $ds-text-muted; }
    PortraitRegionEditor #portrait-regions-source { height: $ds-portrait-review-lines; width: $ds-width-full; }
    PortraitRegionEditor #portrait-regions-detail { height: $ds-height-auto; width: $ds-width-full; }
    PortraitRegionEditor .region-fields { height: $ds-height-auto; width: $ds-width-full; }
    PortraitRegionEditor .region-field { width: $ds-width-fill; height: $ds-height-auto; }
    PortraitRegionEditor Input.portrait-region-input { width: $ds-width-full; }
    PortraitRegionEditor .dialog-buttons { height: $ds-height-auto; width: $ds-width-full; }
    PortraitRegionEditor.region-compact .region-fields,
    PortraitRegionEditor.region-compact .region-toolbar { layout: vertical; }
    """

    def __init__(
        self,
        base: bytes,
        *,
        width: int,
        height: int,
        pixel_sha256: str,
        recipe: PortraitCompositionRecipe | None,
        save: Callable[[PortraitCompositionRecipe], Awaitable[bool]],
        is_current: Callable[[], bool],
    ) -> None:
        super().__init__()
        self._base = base
        self._width, self._height, self._pixel_sha256 = width, height, pixel_sha256
        self._rectangles = (
            {key: getattr(recipe, key) for _, key in REGIONS} if recipe else {}
        )
        self._confirmed = recipe is not None
        self._save, self._is_current = save, is_current
        self._retired = False
        self._saving = False
        self._loading = False
        self._corner: tuple[int, int] | None = None
        self._transform: RegionTransform | None = None
        self._preview_task: asyncio.Task | None = None
        self._preview_timer: Timer | None = None
        self._preview_epoch = 0
        self._input_error: str | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="portrait-regions-dialog", classes="portrait-regions-dialog"):
            with VerticalScroll(classes="portrait-regions-body"):
                yield Static("Portrait expression regions", classes="dialog-title")
                yield Static(
                    f"Prepared base: {self._width}×{self._height} pixels. Choose a region, then click two opposite corners, use Starter boxes, edit coordinates, or nudge with arrows (±1 px, Shift+arrows ±10 px). Image-left/right refer to the picture. Markers: L = left eye, R = right eye, M = mouth.",
                    classes="region-copy",
                    markup=False,
                )
                yield Static(
                    "",
                    id="portrait-regions-summary",
                    classes="region-summary",
                    markup=False,
                )
                with Horizontal(classes="region-toolbar"):
                    yield Select(
                        REGIONS,
                        value="left_eye",
                        allow_blank=False,
                        id="portrait-regions-role",
                        classes="form-select",
                    )
                    yield Button(
                        "Starter boxes",
                        id="portrait-regions-starter",
                        classes="region-preset-button",
                    )
                yield _RegionSource(
                    "Preparing source…", id="portrait-regions-source", markup=False
                )
                with Horizontal(classes="region-fields"):
                    for key, label in (
                        ("x", "X"),
                        ("y", "Y"),
                        ("width", "Width"),
                        ("height", "Height"),
                    ):
                        with Vertical(classes="region-field"):
                            yield Static(f"{label} (pixels)", classes="form-label")
                            yield Input(
                                type="integer",
                                id=f"portrait-region-{key}",
                                classes="form-input portrait-region-input",
                            )
                yield Static(
                    "",
                    id="portrait-regions-validation",
                    classes="region-copy",
                    markup=False,
                )
                yield Static("", id="portrait-regions-detail", markup=False)
                yield Checkbox(
                    "Base: open eyes, closed mouth",
                    value=self._confirmed,
                    id="portrait-regions-neutral",
                    classes="form-checkbox",
                )
                yield Static(
                    "If the base differs, save a suitable portrait or import six ready-made frames. Save regions keeps the currently applied performance.",
                    classes="region-copy",
                    markup=False,
                )
            with Horizontal(classes="dialog-buttons"):
                yield Button(
                    "Save regions",
                    id="portrait-regions-save",
                    variant="primary",
                    disabled=True,
                )
                yield Button("Cancel", id="portrait-regions-cancel")

    def on_mount(self) -> None:
        super().on_mount()
        starter_btn = self.query_one("#portrait-regions-starter", Button)
        if starter_rectangles(self._width, self._height) is None:
            starter_btn.disabled = True
            starter_btn.tooltip = "Base image is too small for starter boxes."
        else:
            starter_btn.tooltip = (
                "Seed non-overlapping starter boxes scaled to this image."
            )
        self._load_fields()
        self.call_after_refresh(self._request_preview)
        self.query_one("#portrait-regions-role").focus()

    def on_resize(self) -> None:
        if self.is_mounted:
            # Stack when four labeled pixel fields cannot fit their text and edges.
            labels = self.query(".region-field .form-label")
            required = sum(
                len(str(label.renderable)) + label.styles.gutter.width
                for label in labels
            )
            self.set_class(self.size.width < required, "region-compact")
            self._corner = self._transform = None
            self._request_preview()

    def _current(self) -> bool:
        return not self._retired and self.is_mounted and self._is_current()

    def _recipe(self, *, confirmed: bool = True) -> PortraitCompositionRecipe:
        recipe = PortraitCompositionRecipe(
            1,
            self._width,
            self._height,
            self._pixel_sha256,
            *(self._rectangles[key] for _, key in REGIONS),
            confirmed,
        )
        validate_recipe_geometry(recipe)
        return recipe

    def _active_role(self) -> str:
        return str(self.query_one("#portrait-regions-role", Select).value)

    def _region_status_summary(self) -> str:
        active_role = self._active_role()
        overlapping: set[str] = set()
        present = [
            (key, self._rectangles[key])
            for _, key in REGIONS
            if key in self._rectangles
        ]
        for idx, (a_key, a_rect) in enumerate(present):
            for b_key, b_rect in present[idx + 1 :]:
                if _rects_overlap(a_rect, b_rect):
                    overlapping.add(a_key)
                    overlapping.add(b_key)
        parts: list[str] = []
        for _, key in REGIONS:
            short = _REGION_SHORT_LABELS[key]
            rect = self._rectangles.get(key)
            if key == active_role and self._input_error is not None:
                parts.append(f"{short} editing…")
            elif rect is None:
                parts.append(f"{short} missing")
            elif (
                min(rect.x, rect.y) < 0
                or min(rect.width, rect.height) < 3
                or rect.x + rect.width > self._width
                or rect.y + rect.height > self._height
            ):
                parts.append(f"{short} invalid")
            elif key in overlapping:
                parts.append(f"{short} overlap")
            else:
                parts.append(f"{short} ✓")
        return " · ".join(parts)

    def _validation_error(self, *, confirmed: bool) -> str | None:
        if self._input_error is not None:
            return self._input_error
        missing = [label for label, key in REGIONS if key not in self._rectangles]
        if missing:
            noun = "region" if len(missing) == 1 else "regions"
            return (
                f"Missing {noun}: {', '.join(missing)}. Select a region and click two corners, "
                "use Starter boxes, or enter coordinates."
            )
        for label, key in REGIONS:
            rect = self._rectangles[key]
            if min(rect.x, rect.y) < 0:
                return f"{label}: X and Y must be 0 or greater."
            if min(rect.width, rect.height) < 3:
                return f"{label}: width and height must be at least 3 pixels."
            if rect.x + rect.width > self._width or rect.y + rect.height > self._height:
                return (
                    f"{label}: exceeds base image bounds ({self._width}×{self._height} px)."
                )
        for idx, (a_label, a_key) in enumerate(REGIONS):
            a_rect = self._rectangles[a_key]
            for b_label, b_key in REGIONS[idx + 1 :]:
                if _rects_overlap(a_rect, self._rectangles[b_key]):
                    return f"{a_label} and {b_label} overlap. Adjust coordinates so regions stay separate."
        if not confirmed:
            return "Confirm that the base portrait has open eyes and a closed mouth before saving."
        try:
            self._recipe(confirmed=confirmed)
        except (ValueError, KeyError):
            return "Set three non-overlapping regions, at least 3×3 pixels each, within the base; confirm open eyes and closed mouth."
        return None

    def _validate(self) -> None:
        confirmed = self.query_one("#portrait-regions-neutral", Checkbox).value
        error = self._validation_error(confirmed=confirmed)
        valid = error is None
        message = (
            "Three regions ready. Save reuses them for this exact prepared source."
            if valid
            else error
        )
        summary = next(iter(self.query("#portrait-regions-summary")), None)
        if summary is not None:
            summary.update(self._region_status_summary())
        validation = next(iter(self.query("#portrait-regions-validation")), None)
        if validation is not None:
            validation.update(message)
        save_btn = next(iter(self.query("#portrait-regions-save")), None)
        if save_btn is not None:
            disabled = not valid or self._saving or not self._current()
            save_btn.disabled = disabled
            if self._saving:
                save_btn.tooltip = "Saving regions…"
            elif not valid:
                save_btn.tooltip = (
                    "Complete three valid non-overlapping regions and confirm open eyes and closed mouth."
                )
            elif not self._current():
                save_btn.tooltip = "Region editor is no longer active."
            else:
                save_btn.tooltip = None

    def _load_fields(self) -> None:
        self._loading = True
        try:
            role = self._active_role()
            rect = self._rectangles.get(role)
            for key in ("x", "y", "width", "height"):
                self.query_one(f"#portrait-region-{key}", Input).value = (
                    str(getattr(rect, key)) if rect else ""
                )
        finally:
            self._loading = False
        self._validate()

    @on(Select.Changed, "#portrait-regions-role")
    def _role_changed(self, event: Select.Changed) -> None:
        event.stop()
        self._corner = None
        self._input_error = None
        self._load_fields()
        self._request_preview()

    @on(Input.Changed)
    def _coordinates_changed(self, event: Input.Changed) -> None:
        event.stop()
        if self._loading:
            return
        role = self._active_role()
        label = _REGION_LABELS.get(role, role)
        raw_values = tuple(
            self.query_one(f"#portrait-region-{key}", Input).value.strip()
            for key in ("x", "y", "width", "height")
        )
        if any(not raw for raw in raw_values):
            self._input_error = (
                f"{label}: enter integer X, Y, width, and height (last valid box kept in preview)."
                if role in self._rectangles
                else f"{label}: enter integer X, Y, width, and height."
            )
            self._validate()
            return
        try:
            x, y, width, height = (int(raw) for raw in raw_values)
        except ValueError:
            self._input_error = (
                f"{label}: coordinates must be whole numbers (last valid box kept in preview)."
                if role in self._rectangles
                else f"{label}: coordinates must be whole numbers."
            )
            self._validate()
            return
        if min(x, y) < 0:
            self._input_error = f"{label}: X and Y must be 0 or greater."
            self._validate()
            return
        if min(width, height) < 3:
            self._input_error = f"{label}: width and height must be at least 3 pixels."
            self._validate()
            return
        if x + width > self._width or y + height > self._height:
            self._input_error = (
                f"{label}: exceeds base image bounds ({self._width}×{self._height} px)."
            )
            self._validate()
            return
        self._input_error = None
        self._rectangles[role] = PixelRect(x, y, width, height)
        self._validate()
        self._schedule_debounced_preview()

    @on(Checkbox.Changed)
    def _confirmation_changed(self, event: Checkbox.Changed) -> None:
        event.stop()
        self._validate()

    def action_nudge(self, dx: int, dy: int) -> None:
        """Nudge the active region box by (dx, dy) pixels when not inside an Input/Select."""
        if not self._current() or self._saving:
            return
        focused = self.focused
        if focused is not None and any(
            isinstance(node, (Input, Select)) for node in focused.ancestors_with_self
        ):
            return
        role = self._active_role()
        rect = self._rectangles.get(role)
        if rect is None:
            return
        new_x = min(max(0, rect.x + dx), self._width - rect.width)
        new_y = min(max(0, rect.y + dy), self._height - rect.height)
        if (new_x, new_y) == (rect.x, rect.y):
            return
        self._corner = None
        self._input_error = None
        self._rectangles[role] = PixelRect(new_x, new_y, rect.width, rect.height)
        self._load_fields()
        self._request_preview()

    def _apply_starter_boxes(self) -> None:
        if not self._current() or self._saving:
            return
        boxes = starter_rectangles(self._width, self._height)
        if boxes is None:
            return
        self._corner = None
        self._input_error = None
        self._rectangles = boxes
        self._load_fields()
        self._request_preview()

    def select_corner(self, x: int, y: int) -> None:
        """Two clicks select inclusive endpoint pixels; no letterbox coordinates escape."""
        if not self._current() or self._saving or self._transform is None:
            return
        point = self._transform.source_point(x, y)
        if point is None:
            return
        if self._corner is None:
            self._corner = point
            self.query_one("#portrait-regions-validation", Static).update(
                f"First corner: {point}. Select the opposite corner."
            )
            return
        first, self._corner = self._corner, None
        role = self._active_role()
        self._input_error = None
        self._rectangles[role] = PixelRect(
            min(first[0], point[0]),
            min(first[1], point[1]),
            abs(first[0] - point[0]) + 1,
            abs(first[1] - point[1]) + 1,
        )
        self._load_fields()
        self._request_preview()

    def _stop_preview_timer(self) -> None:
        timer = self._preview_timer
        self._preview_timer = None
        if timer is not None:
            timer.stop()

    def _schedule_debounced_preview(self) -> None:
        self._stop_preview_timer()
        if self._current():
            self._preview_timer = self.set_timer(
                _PREVIEW_DEBOUNCE_SECONDS, self._flush_debounced_preview
            )

    def _flush_debounced_preview(self) -> None:
        self._preview_timer = None
        if self._current():
            self._request_preview()

    def _request_preview(self) -> None:
        self._stop_preview_timer()
        self._preview_epoch += 1
        if self._current() and (
            self._preview_task is None or self._preview_task.done()
        ):
            self._preview_task = asyncio.create_task(self._refresh_preview())

    async def _refresh_preview(self) -> None:
        while self._current():
            epoch = self._preview_epoch
            source = next(iter(self.query("#portrait-regions-source")), None)
            detail = next(iter(self.query("#portrait-regions-detail")), None)
            if source is None or detail is None:
                return
            box = (
                max(1, source.content_size.width),
                max(1, source.content_size.height),
            )
            try:
                try:
                    recipe = self._recipe()
                except (ValueError, KeyError):
                    recipe = None
                result = await asyncio.to_thread(
                    _render,
                    self._base,
                    recipe,
                    dict(self._rectangles),
                    self._active_role(),
                    box,
                    self.app.console.no_color,
                )
                if (
                    not self._current()
                    or not source.is_attached
                    or not detail.is_attached
                ):
                    return
                if epoch == self._preview_epoch:
                    overview, detail_text, self._transform = result
                    source.update(overview)
                    detail.update(detail_text)
                    return
            except (ValueError, OSError, ImportError, MemoryError):
                if self._current():
                    source.update(
                        "Preview unavailable. Numeric coordinates remain available."
                    )
                return

    @on(Button.Pressed)
    async def _pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id == "portrait-regions-cancel":
            self.action_cancel()
        elif event.button.id == "portrait-regions-starter":
            self._apply_starter_boxes()
        elif (
            event.button.id == "portrait-regions-save"
            and not self._saving
            and self._current()
            and self._input_error is None
        ):
            self._saving = True
            self._validate()
            for control in self.query("Input, Select, Checkbox, Button"):
                control.disabled = True
            saved = False
            validation = self.query_one("#portrait-regions-validation", Static)
            try:
                saved = await self._save(
                    self._recipe(
                        confirmed=self.query_one(
                            "#portrait-regions-neutral", Checkbox
                        ).value
                    )
                )
                if self._current() and saved:
                    self.dismiss_safe_once_when_on_top(True)
            finally:
                self._saving = False
                from ..quit_while_working import forget_quit_refusal

                forget_quit_refusal(self)
                if self._current() and validation.is_attached:
                    for control in self.query("Input, Select, Checkbox, Button"):
                        control.disabled = False
                    if starter_rectangles(self._width, self._height) is None:
                        for starter in self.query("#portrait-regions-starter"):
                            starter.disabled = True
                    self._validate()
                    if not saved:
                        validation.update(
                            "Regions could not be saved. If the source or settings changed, Cancel and Prepare again. Current artwork kept."
                        )

    async def _perform_safe_cancel(self, *, source: str) -> None:
        del source
        self.action_cancel()

    def action_cancel(self) -> None:
        if not self._saving:
            self.retire()

    async def confirm_quit(self) -> bool:
        """Refuse Ctrl+Q while the regions save, as Cancel does (TASK-38747).

        Returns:
            True to let the quit proceed; False to stay.
        """
        if not self._saving:
            return True
        from ..quit_while_working import refuse_quit_while_working

        return await refuse_quit_while_working(
            self, "The portrait regions are still being saved."
        )

    def retire(self) -> None:
        """Fence asynchronous preview completion before retiring its exact owner."""
        self._retired = True
        self._transform = None
        self._stop_preview_timer()
        if not self.is_mounted:
            # Pushed but not mounted yet: close once it is, or the opener's
            # push_screen_wait (and the controller's close) never returns
            # (TASK-38979). The queued call runs after mount.
            self.call_later(self.retire)
        else:
            for source in self.query("#portrait-regions-source"):
                source.update("Region editor retired.")
            for detail in self.query("#portrait-regions-detail"):
                detail.update("")
            self.dismiss_safe_once_when_on_top(False)

    def on_unmount(self) -> None:
        self._stop_preview_timer()
        self._retired = True
        self._base = b""
        super().on_unmount()
