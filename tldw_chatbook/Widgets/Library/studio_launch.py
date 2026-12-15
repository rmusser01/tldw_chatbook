"""Explicit approval and restart-safe recovery for a Studio experiment."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from uuid import uuid4

from textual.app import ComposeResult
from textual.widgets import Button, Checkbox, Collapsible, Static

from ...tldw_api.exceptions import APIRequestError
from ...tldw_api.prompt_studio_schemas import (
    PromptStudioAblationCreateResponse,
    PromptStudioAblationPreview,
    PromptStudioAblationPreviewRequest,
)
from .studio_ablation import examples_text, preview_summary
from .studio_pending import PendingLaunch, PendingStore

if TYPE_CHECKING:
    from .studio_scoring_modal import StudioScoringDialog


def failure_detail(exc: Exception) -> dict:
    """Ignore unstructured transport diagnostics and server-provided prose."""
    body = getattr(exc, "response_data", None)
    detail = body.get("detail") if isinstance(body, dict) else None
    return detail if isinstance(detail, dict) else {}


class AblationLaunch:
    """Separate the editable preview from a potentially accepted submission."""

    def __init__(self, view: StudioScoringDialog):
        self.view = view
        self.store: PendingStore | None = None
        self.pending: PendingLaunch | None = None
        self.busy = False
        self.discard_armed = False

    def controls(self) -> ComposeResult:
        yield Static("", id="pending-launch", markup=False)
        yield Button("Retry same job", id="retry-same", classes="library-studio-hidden")
        yield Button(
            "Discard pending request",
            id="discard-request",
            classes="library-studio-hidden",
        )
        yield Button(
            "Check recovery again", id="check-recovery", classes="library-studio-hidden"
        )

    async def restore(self) -> None:
        """Show the pending job for this authenticated scope without dispatching it."""
        view = self.view
        if self.busy or not view.active():
            return
        self.busy = True
        if self.store is None and view.query_one("#check-recovery", Button).display:
            view.feedback("")
        try:
            server, account = await view.service.ablation_account()
            if not view.active():
                return
            store = PendingStore(server, account, view.project_id)
            pending = await asyncio.to_thread(store.read)
            if view.active():
                self.store, self.pending = store, pending
        except Exception:
            if view.active():
                self.store = None
                view.feedback(
                    "Connect to the server and check private profile storage before launching."
                )
        finally:
            self.busy = False
            if view.active():
                self.sync()

    def sync(self) -> None:
        """Allow either recovery or a fresh approved launch, never both."""
        view = self.view
        if not view.active():
            return
        pending = self.pending
        for name in ("retry-same", "discard-request", "check-recovery"):
            button = view.query_one_optional(f"#{name}", Button)
            if button is None:
                continue
            show = (
                self.store is None if name == "check-recovery" else pending is not None
            )
            button.set_class(not show, "library-studio-hidden")
            button.disabled = self.busy or (name != "check-recovery" and not self.store)
        approved = view.query_one_optional("#approve-examples", Checkbox)
        if approved is not None:
            approved.disabled = not view.preview_request or self.busy or bool(pending)
        view.query("#launch").set(
            disabled=approved is None
            or approved.disabled
            or not approved.value
            or self.store is None
        )
        text = ""
        if pending:
            data = pending.request
            model = data["model_config"]
            job = (
                f"Optimization #{pending.optimization_id}"
                if pending.optimization_id
                else "Unconfirmed launch"
            )
            text = (
                f"{job} · original #{data['initial_prompt_id']} and rewrite #{data['rewrite_prompt_id']}\n"
                f"{model['provider']} / {model['model']} · {len(data['test_case_ids'])} cases. "
                "Retry uses the approved settings, regardless of form edits."
            )
            if self.discard_armed:
                text += "\nThis job may already exist. A new launch could incur duplicate charges."
        view.update_text("#pending-launch", text)

    async def preview(self, request: dict, generation: int) -> None:
        view = self.view
        try:
            result = await view.service.preview_ablation(request)
            preview = PromptStudioAblationPreview.model_validate(result)
            preview.check_request(
                PromptStudioAblationPreviewRequest.model_validate(request)
            )
            data = preview.model_dump(by_alias=True)
        except Exception as exc:
            if view.active(generation):
                code = failure_detail(exc).get("code")
                if (
                    code == "experiment_too_large"
                    or getattr(exc, "status_code", None) == 413
                ):
                    view.feedback("Select fewer or shorter cases and preview again.")
                elif code == "incompatible_sources":
                    view.feedback(
                        "Choose two compatible versions without examples from one family."
                    )
                else:
                    view.feedback(
                        "Four-way preview unavailable. Check server support, access and saved versions."
                    )
            return
        if not view.active(generation) or view.request() != request:
            return
        review = view.query_one_optional("#example-review", Collapsible)
        if review is None or view.query_one_optional("#examples", Static) is None:
            view.reset_preview()
            return
        view.update_text("#split", preview_summary(data))
        view.update_text("#examples", examples_text(data))
        view.feedback("")
        if data["ready"]:
            review.collapsed = False
            view.preview_request = {
                **request,
                "preview_digest": data["digest"],
                "approved_examples_digest": data["examples_digest"],
            }
            view.launch_key = str(uuid4())
        self.sync()

    def start(self, *, retry: bool = False) -> None:
        view = self.view
        if self.busy or not self.store or not view.active():
            return
        if retry:
            launch = self.pending
            if not launch:
                return
        else:
            if (
                self.pending
                or not view.preview_request
                or not view.launch_key
                or not view.query_one("#approve-examples", Checkbox).value
            ):
                return
            approved = {
                k: v
                for k, v in view.preview_request.items()
                if k not in {"preview_digest", "approved_examples_digest"}
            }
            if approved != view.request():
                view.reset_preview()
                view.feedback("Settings changed. Preview again.")
                return
            launch = PendingLaunch(view.preview_request, view.launch_key)
        self.busy = True
        self.discard_armed = False
        view.query_one("#discard-request", Button).label = "Discard pending request"
        self.sync()
        view.query_one("#preview", Button).disabled = True
        view.run_worker(
            self.submit(launch, retry, view.generation), group="ablation-submit"
        )

    async def submit(self, launch: PendingLaunch, retry: bool, generation: int) -> None:
        view = self.view
        store = self.store

        def approved() -> bool:
            if retry:
                return True
            approval = view.query_one_optional("#approve-examples", Checkbox)
            return (
                generation == view.generation
                and view.launch_key == launch.key
                and view.request()
                == {
                    k: v
                    for k, v in launch.request.items()
                    if k not in {"preview_digest", "approved_examples_digest"}
                }
                and approval is not None
                and approval.value
                and view.query_one_optional("#examples", Static) is not None
            )

        try:
            server, account = await view.service.ablation_account()
            if not view.active():
                return
            if not approved():
                view.feedback("Settings changed. Preview again.")
                return
            if PendingStore(server, account, view.project_id).path != store.path:
                view.feedback("Account changed. Reopen Prompt Studio.")
                return
            if retry:
                if await asyncio.to_thread(store.read) != launch:
                    raise ValueError("Pending receipt changed")
            else:
                launch = await asyncio.to_thread(store.save, launch.request, launch.key)
            if not view.active():
                return
            if not approved():
                await asyncio.to_thread(store.clear, launch.key)
                if view.active():
                    view.feedback("Settings changed. Preview again.")
                return
            self.pending = launch
            self.sync()
            view.feedback("Confirming experiment…")
            try:
                accepted = await view.service.create_ablation(
                    launch.request, idempotency_key=launch.key
                )
                receipt = PromptStudioAblationCreateResponse.model_validate(
                    {
                        "success": True,
                        "data": {
                            "optimization": accepted["optimization"],
                            "job_id": accepted["job_id"],
                        },
                    }
                ).data
                receipt.optimization.check_request(launch.request)
                opt_id = receipt.optimization.id
                if launch.optimization_id not in (None, opt_id):
                    raise ValueError("Unexpected receipt")
            except Exception as exc:
                if not view.active():
                    return
                detail = failure_detail(exc)
                code = detail.get("code")
                validation_error = (
                    isinstance(exc, APIRequestError)
                    and isinstance(exc.response_data, dict)
                    and isinstance(exc.response_data.get("detail"), list)
                )
                if (
                    validation_error
                    or code
                    in (
                        "preview_changed",
                        "idempotency_conflict",
                        "preview_not_ready",
                        "experiment_too_large",
                        "incompatible_sources",
                        "incomplete_training_provenance",
                        "ablation_disabled",
                    )
                    or getattr(exc, "status_code", None) in (400, 413, 422)
                ):
                    await self.clear(launch.key)
                    if view.active():
                        view.feedback(
                            "The server refused this launch. Check access and settings. Preview again."
                        )
                else:
                    oid = detail.get("optimization_id")
                    if code == "dispatch_pending" and type(oid) is int and oid > 0:
                        self.pending = await asyncio.to_thread(
                            store.save, launch.request, launch.key, oid
                        )
                    if view.active():
                        view.feedback(
                            "Launch unconfirmed. Retry same job to recover it."
                        )
                return
            if view.active():
                try:
                    await self.clear(launch.key)
                except Exception:
                    self.store = None
                    if view.active():
                        view.accepted(opt_id, receipt.job_id)
                        view.feedback(
                            f"Optimization #{opt_id} accepted. Check private storage to clear the recovery record."
                        )
                    return
                if view.active():
                    view.accepted(opt_id, receipt.job_id)
        except Exception:
            if view.active():
                self.store = None
                view.feedback(
                    "Check the active account and private storage. Check recovery before submitting again."
                )
        finally:
            self.busy = False
            if view.active():
                view.query("#preview").set(disabled=False)
                self.sync()

    async def clear(self, key: str) -> None:
        await asyncio.to_thread(self.store.clear, key)
        self.pending = None
        if self.view.active():
            self.view.reset_preview()

    async def discard(self) -> None:
        view = self.view
        if self.busy or not self.pending or not self.store or not view.active():
            return
        if not self.discard_armed:
            self.discard_armed = True
            self.sync()
            view.feedback(
                "This job may already exist. Discarding can cause duplicate charges on a new launch."
            )
            view.query_one("#discard-request", Button).label = "Confirm discard"
            return
        self.busy = True
        try:
            await self.clear(self.pending.key)
            if view.active():
                view.feedback(
                    "Pending request discarded. Preview again for a new launch."
                )
        except Exception:
            if view.active():
                view.feedback(
                    "Could not clear the pending launch from private storage."
                )
        finally:
            self.busy = False
            self.discard_armed = False
            if view.active():
                discard = view.query_one_optional("#discard-request", Button)
                if discard is not None:
                    discard.label = "Discard pending request"
                self.sync()
