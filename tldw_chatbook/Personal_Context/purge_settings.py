"""Content-free Settings projection and finite original-owner execution."""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Callable
from dataclasses import dataclass

from .purge_models import PersonalContextPurgeResult


@dataclass(frozen=True, slots=True)
class PurgeSettingsControls:
    """Presentation only; buttons never confer permission to purge or bootstrap."""

    result: PersonalContextPurgeResult
    action: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.result, PersonalContextPurgeResult)
            or self.action not in {None, "check", "finish"}
            or (
                self.action == "check"
                and (
                    self.result.state != "no_barrier"
                    or self.result.generation is not None
                    or self.result.reason is not None
                )
            )
            or (
                self.action == "finish"
                and (
                    self.result.state != "retry_required"
                    or self.result.generation is None
                )
            )
        ):
            raise ValueError("personal_context_purge_controls_invalid")


async def settle_purge_settings_call[Result](
    operation: Callable[[], Result],
) -> Result:
    """Retain finite native work through cancellation and consume its outcome."""

    work = asyncio.get_running_loop().run_in_executor(
        None, contextvars.copy_context().run, operation
    )
    cancellation = None
    while not work.done():
        try:
            await asyncio.shield(work)
        except asyncio.CancelledError as error:
            cancellation = cancellation or error
        except Exception:  # noqa: BLE001 - propagate the settled original failure
            break
    if cancellation is not None:
        work.exception()
        raise cancellation
    return work.result()
