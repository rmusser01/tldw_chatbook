"""Coordinate Studio cancellation, retry, and canonical publication."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace

from .contracts import QualifiedWorkspaceRef
from .studio_generation import (
    ResearchStudioGenerator,
    StudioGeneratedOutput,
    StudioJobRunning,
    StudioRetryUnavailable,
    StudioTargetChanged,
)
from .studio_models import (
    ResearchGenerationConfig,
    ResearchStudioRequest,
    WorkspaceOutputRef,
)
from .studio_provenance import generation_metadata


@dataclass(slots=True)
class StudioAttempt:
    request: ResearchStudioRequest
    replace_output: WorkspaceOutputRef | None
    supersedes: WorkspaceOutputRef | None
    generated: StudioGeneratedOutput | None = None
    saved: WorkspaceOutputRef | None = None
    truncated: bool = False
    # False once the owner said that repeating this operation cannot continue it.
    retryable: bool = True
    # The owner has a job that Retry reconnects to.
    job_running: bool = False
    # Saved as a new output, because the one to replace or follow had changed.
    target_changed: bool = False
    # Where the save got to, so Retry finds an output whose reply was lost.
    save_target: tuple[WorkspaceOutputRef | None, WorkspaceOutputRef | None] | None = (
        None
    )

    @property
    def unsaved_result(self) -> bool:
        """Whether closing the app would lose a finished provider result."""
        return self.generated is not None and self.retryable

    @property
    def resumable(self) -> bool:
        """Whether Retry continues this work instead of paying for it again."""
        return self.unsaved_result or (
            self.job_running and self.retryable and self.saved is None
        )


type StudioAttempts = dict[tuple[QualifiedWorkspaceRef, str], StudioAttempt]


class ResearchStudioService:
    """Keep a bounded set of retries attached to their original owner."""

    def __init__(
        self,
        generator: ResearchStudioGenerator,
        owner,
        *,
        attempts: StudioAttempts | None = None,
    ) -> None:
        self.generator = generator
        self.owner = owner
        # Every Research screen builds new adapters. The app passes the same
        # attempts to each, so a pending retry outlives the screen.
        self._attempts: StudioAttempts = {} if attempts is None else attempts
        self._active: dict[tuple[QualifiedWorkspaceRef, str], asyncio.Event] = {}

    async def generate(
        self,
        request: ResearchStudioRequest,
        on_chunk: Callable[[str], None],
        cancel_event: asyncio.Event,
        *,
        replace_output: WorkspaceOutputRef | None = None,
        supersedes: WorkspaceOutputRef | None = None,
    ) -> WorkspaceOutputRef:
        key = (request.workspace, request.operation_id)
        if key in self._active:
            raise ValueError("This output is already being generated")
        attempt = self._attempts.get(key)
        if attempt is None:
            # Provenance is written after the provider call. Refuse labels it
            # cannot hold before anything is sent or paid for.
            generation_metadata(request, supersedes)
            attempt = StudioAttempt(request, replace_output, supersedes)
            self._attempts[key] = attempt
        elif (attempt.request, attempt.replace_output, attempt.supersedes) != (
            request,
            replace_output,
            supersedes,
        ):
            raise ValueError("The generation operation already has a different request")
        if attempt.saved is not None:
            return attempt.saved

        self._active[key] = cancel_event
        try:
            if attempt.generated is None:
                native_generator = getattr(self.owner, "generate_native", None)
                generated = (
                    await native_generator(request, cancel_event=cancel_event)
                    if native_generator is not None else None
                )
                if generated is None:
                    generated = await self.generator.generate(
                        request, on_chunk=on_chunk, cancel_event=cancel_event
                    )
                if generated.status == "failed":
                    raise ValueError(generated.failure_reason)
                if generated.status == "complete":
                    attempt.generated = generated
            else:
                generated = attempt.generated
            if generated.status == "complete" and generated.native_owner is None and not cancel_event.is_set():
                prepare = getattr(self.owner, "prepare_output", None)
                prepared = await prepare(request, generated, cancel_event=cancel_event) if prepare else None
                if prepared is not None:
                    generated = prepared
                    if prepared.status == "complete":
                        attempt.generated = prepared
            if cancel_event.is_set() and generated.native_owner is None:
                # An item its owner already created still gets its workspace link.
                generated = StudioGeneratedOutput("cancelled")
            attempt.truncated = generated.truncated
            result = await self._save(attempt, generated)
            if (
                result.workspace != request.workspace
                or result.output_kind is not request.output_kind
            ):
                raise ValueError(
                    "The owner returned an output from a different workspace or kind"
                )
            if result.status == "complete":
                attempt.saved = result
                attempt.generated = None
            return result
        except StudioRetryUnavailable:
            attempt.retryable = False
            raise
        except StudioJobRunning:
            attempt.job_running = True
            raise
        finally:
            del self._active[key]
            # Past the limit, forget the oldest entries that hold nothing Retry needs.
            idle = [
                row
                for row, kept in self._attempts.items()
                if row not in self._active and not kept.resumable
            ]
            for stale in idle[: max(0, len(self._attempts) - 32)]:
                del self._attempts[stale]

    async def _save(
        self, attempt: StudioAttempt, generated: StudioGeneratedOutput
    ) -> WorkspaceOutputRef:
        """Save the result, as a new output if the one to replace has changed."""
        request = attempt.request
        if generated.sources:
            # Record the sources that were read, not every selected one.
            request = replace(request, source_snapshot=generated.sources)
        replaced, previous = attempt.save_target or (
            attempt.replace_output,
            attempt.supersedes,
        )
        while True:
            try:
                return await self.owner.save(
                    request, generated, replace_output=replaced, supersedes=previous
                )
            except StudioTargetChanged:
                if replaced is None and previous is None:
                    raise
                # Follow an edited output. One that is gone has nothing to follow.
                replaced, previous = attempt.save_target = None, replaced
                attempt.target_changed = True

    def cancel(self, ref: QualifiedWorkspaceRef, operation_id: str) -> bool:
        event = self._active.get((ref, operation_id))
        if event is None:
            return False
        event.set()
        return True

    def attempt(self, request: ResearchStudioRequest) -> StudioAttempt | None:
        return self._attempts.get((request.workspace, request.operation_id))

    def pending(self, ref: QualifiedWorkspaceRef) -> StudioAttempt | None:
        """Return what Retry should run: a finished result, a job, or the last run."""
        attempts = [
            attempt
            for (workspace, _), attempt in reversed(self._attempts.items())
            if workspace == ref
        ]
        for attempt in attempts:
            if attempt.unsaved_result:
                return attempt
        for attempt in attempts:
            if attempt.resumable:
                return attempt
        latest = attempts[0] if attempts else None
        return latest if latest and latest.retryable and latest.saved is None else None

    def forget_workspace(self, ref: QualifiedWorkspaceRef) -> None:
        """Drop the operations of a deleted workspace, which nothing can save."""
        for key in [key for key in self._attempts if key[0] == ref]:
            del self._attempts[key]

    def options_for(
        self, output: WorkspaceOutputRef
    ) -> ResearchGenerationConfig | None:
        """Return the options of an output saved since the app started."""
        for attempt in reversed(self._attempts.values()):
            saved = attempt.saved
            if saved and (saved.workspace, saved.owner_kind, saved.owner_id) == (
                output.workspace,
                output.owner_kind,
                output.owner_id,
            ):
                return attempt.request.generation
        return None

    def has_attempt(self, request: ResearchStudioRequest) -> bool:
        attempt = self._attempts.get((request.workspace, request.operation_id))
        return attempt is not None and attempt.request == request

    async def retry(
        self, ref: QualifiedWorkspaceRef, operation_id: str
    ) -> WorkspaceOutputRef:
        attempt = self._attempts.get((ref, operation_id))
        if attempt is None:
            raise ValueError("The output retry is unavailable. Generate a new output.")
        return await self.generate(
            attempt.request,
            lambda _chunk: None,
            asyncio.Event(),
            replace_output=attempt.replace_output,
            supersedes=attempt.supersedes,
        )
