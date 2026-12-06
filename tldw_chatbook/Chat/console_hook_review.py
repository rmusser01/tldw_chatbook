"""Detached runtime-owned initial hook-review presentation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from tldw_chatbook.Agents.hook_permissions import HookReviewSnapshot


@dataclass(frozen=True, slots=True)
class HookReviewResult:
    kind: Literal["ready", "cancel", "settings"]
    snapshot: HookReviewSnapshot | None = None


@dataclass(frozen=True, slots=True)
class ConsoleHookReviewProjection:
    review_id: str
    session_id: str
    generation: int
    snapshot: HookReviewSnapshot = field(repr=False)
    waiting_for_send: bool
    presentation_token: object = field(repr=False)
    attachment_generation: int
    busy: bool


@runtime_checkable
class HookReviewScreen(Protocol):
    """A screen that offers the runtime its hook-review projection (public)."""

    hook_review_projection: Any


def screen_hook_review_projection(screen: Any) -> Any:
    """Return ``screen``'s hook-review projection, or None if it has none."""
    return screen.hook_review_projection if isinstance(screen, HookReviewScreen) else None


def is_hook_review_presentation_current(
    view: Any,
    disposed: bool,
    review_id: str,
    generation: int,
    token: object,
    attached_generation: int,
) -> bool:
    """Return whether ``view`` still holds the active hook-review presentation."""
    if disposed or view is None:
        return False
    try:
        projection = screen_hook_review_projection(view.app.screen)
    except (AttributeError, RuntimeError):
        return False
    return bool(
        projection is not None
        and projection.review_id == review_id
        and projection.generation == generation
        and projection.presentation_token is token
        and projection.attachment_generation == attached_generation
    )


async def await_hook_review_work(task: Any) -> Any:
    """Retain the finite hook-review task through repeated waiter cancellation."""
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as error:
            cancelled = error
        except BaseException:  # noqa: BLE001 - continue owned shutdown with existing failure policy
            break
    if cancelled is not None:
        if not task.cancelled():
            task.exception()
        raise cancelled
    return task.result()
