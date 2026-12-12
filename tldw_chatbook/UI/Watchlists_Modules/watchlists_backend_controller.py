from __future__ import annotations

import inspect
from typing import Any

from loguru import logger

from ...Subscriptions.watchlist_item_page import WatchlistItemPage


class WatchlistsBackendController:
    """Route watchlist operations to the active local/server authority."""

    #: `get_overview_data()`'s `latest_run_status` sentinels (UAT batch-5
    #: review, finding I1). Kept apart from both a real DB-sourced status
    #: string ("completed"/"failed"/"running"/"unknown") and `None` ("no
    #: runs yet" -- the healthy, simply-unrun case TASK-2313, AC#2 fixed).
    #: `scope_service` being entirely unwired is a DIFFERENT condition from
    #: a healthy watchlist that has never run, and collapsing the two into
    #: the same `None` (as an earlier version of this fix did) silently
    #: reads "the feature is not wired up" as "this watchlist is fine and
    #: just hasn't checked yet" -- the exact class of dishonesty this UAT
    #: programme exists to remove. `LOOKUP_FAILED_STATUS` is the sibling
    #: for `WatchlistsCollectionsScreen._refresh_overview_data`'s own
    #: except-handler fallback (a REAL exception calling this method, not a
    #: missing service) -- kept distinct from both other states rather than
    #: reusing the old bare "unavailable" literal, so a real fault can never
    #: render identically to "not wired up" or "no runs yet" either.
    NOT_CONFIGURED_STATUS = "not_configured"
    LOOKUP_FAILED_STATUS = "lookup_failed"
    _CREATE_FORM_SOURCE_TYPES = {
        "local": ("rss", "atom", "url"),
        "server": ("rss", "site", "forum"),
    }

    def __init__(
        self,
        *,
        app_instance: Any,
        scope_service: Any,
        server_service: Any,
        notification_dispatch_service: Any = None,
    ) -> None:
        self.app_instance = app_instance
        self.scope_service = scope_service
        self.server_service = server_service
        self.notification_dispatch_service = notification_dispatch_service

    @staticmethod
    def _normalize_backend(runtime_backend: Any) -> str:
        return str(runtime_backend or "local").strip().lower() or "local"

    def create_form_source_types(
        self, *, runtime_backend: str | None = None
    ) -> tuple[str, ...]:
        """Return the selected backend's ordered create-form source types.

        Args:
            runtime_backend: Backend contract to inspect. ``None`` defaults
                to the local backend during controller normalization.

        Returns:
            Ordered source-type identifiers supported by that backend's
            create form.

        Raises:
            ValueError: If the backend is invalid or unavailable.
        """
        backend = self._normalize_backend(runtime_backend)
        capability = getattr(self.scope_service, "create_form_source_types", None)
        if not callable(capability):
            return self._CREATE_FORM_SOURCE_TYPES[backend]
        try:
            return tuple(capability(runtime_backend=backend))
        except Exception as exc:
            logger.debug(
                "Watchlists create-form source types unavailable; using defaults "
                "(failure_type={}).",
                type(exc).__name__,
            )
            return self._CREATE_FORM_SOURCE_TYPES[backend]

    async def _maybe_await(self, value: Any) -> Any:
        if inspect.isawaitable(value):
            return await value
        return value

    async def list_sources(
        self, *, runtime_backend: str | None = None, **kwargs: Any
    ) -> list[dict[str, Any]]:
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.list_watch_items(runtime_backend=backend, **kwargs)
        )
        return [dict(item) for item in list(result or [])]

    async def list_items(
        self, *, runtime_backend: str | None = None, **kwargs: Any
    ) -> list[dict[str, Any]]:
        """List watchlist content items through the scope service."""
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.list_items(runtime_backend=backend, **kwargs)
        )
        return [dict(item) for item in list(result or [])]

    async def list_reader_items_page(
        self, *, runtime_backend: str | None = None, **kwargs: Any
    ) -> WatchlistItemPage:
        """Return the typed Reader page without shape coercion.

        Args:
            runtime_backend: Target backend, normalized before routing.
            **kwargs: Reader query arguments for the scope service.

        Returns:
            The exact typed page returned by the scope service.
        """
        backend = self._normalize_backend(runtime_backend)
        return await self._maybe_await(
            self.scope_service.list_reader_items_page(runtime_backend=backend, **kwargs)
        )

    async def count_reader_item_arrivals(
        self, *, runtime_backend: str | None = None, **kwargs: Any
    ) -> int:
        """Return the number of matching items newer than the Reader snapshot.

        Args:
            runtime_backend: Target backend, normalized before routing.
            **kwargs: Reader query arguments for the scope service.

        Returns:
            Number of matching arrivals.
        """
        backend = self._normalize_backend(runtime_backend)
        return int(
            await self._maybe_await(
                self.scope_service.count_reader_item_arrivals(
                    runtime_backend=backend, **kwargs
                )
            )
        )

    async def create_source(
        self, *, runtime_backend: str | None = None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.create_watch_item(
                runtime_backend=backend, payload=payload
            )
        )
        return dict(result)

    async def update_source(
        self,
        *,
        runtime_backend: str | None = None,
        item_id: Any,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.update_watch_item(
                runtime_backend=backend, item_id=item_id, payload=payload
            )
        )
        return dict(result)

    async def delete_source(
        self, *, runtime_backend: str | None = None, item_id: Any
    ) -> dict[str, Any]:
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.delete_watch_item(
                runtime_backend=backend, item_id=item_id
            )
        )
        return dict(result)

    async def list_runs(
        self, *, runtime_backend: str | None = None, **kwargs: Any
    ) -> list[dict[str, Any]]:
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.list_runs(runtime_backend=backend, **kwargs)
        )
        return [dict(item) for item in list(result or [])]

    async def get_run(
        self, *, runtime_backend: str | None = None, run_id: Any
    ) -> dict[str, Any]:
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.get_run(runtime_backend=backend, run_id=run_id)
        )
        return dict(result)

    async def observe_run(
        self, *, runtime_backend: str | None = None, run_id: Any
    ) -> dict[str, Any]:
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.observe_run(runtime_backend=backend, run_id=run_id)
        )
        return dict(result)

    async def cancel_run(
        self, *, runtime_backend: str | None = None, run_id: Any
    ) -> dict[str, Any]:
        """Cancel an in-progress watchlist run.

        Args:
            runtime_backend: Target backend (``local`` or ``server``).
            run_id: Identifier of the run to cancel.

        Returns:
            Cancellation result metadata.
        """
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.cancel_run(runtime_backend=backend, run_id=run_id)
        )
        return dict(result)

    async def launch_run(
        self,
        *,
        runtime_backend: str | None = None,
        source_id: Any = None,
        job_id: Any = None,
    ) -> dict[str, Any]:
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.launch_run(
                runtime_backend=backend, source_id=source_id, job_id=job_id
            )
        )
        return dict(result)

    async def preview_source(
        self, *, runtime_backend: str | None = None, source_config: dict[str, Any]
    ) -> dict[str, Any]:
        """Preview a watchlist source through the scope service.

        Args:
            runtime_backend: Target backend (``local`` or ``server``).
            source_config: Source configuration (URL, parser, etc.).

        Returns:
            Preview result containing items and log text.
        """
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.preview_source(
                runtime_backend=backend, source_config=source_config
            )
        )
        return dict(result)

    async def check_now(
        self, *, runtime_backend: str | None = None, source_id: Any
    ) -> dict[str, Any]:
        """Trigger an immediate check for a watchlist source.

        Args:
            runtime_backend: Target backend (``local`` or ``server``).
            source_id: Identifier of the source to check.

        Returns:
            Run metadata for the launched check.
        """
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.check_now(runtime_backend=backend, source_id=source_id)
        )
        return dict(result)

    async def check_all(
        self, *, runtime_backend: str | None = None, source_ids: list[Any]
    ) -> dict[str, Any]:
        """Check each given source in turn (TASK-3791 plan task 5).

        The refresh-half of `r`: the screen supplies the ELIGIBLE ids (it
        owns the active/paused call), and this iterates them sequentially --
        the local executor serializes runs already, so concurrency is not
        this method's risk to take. A source whose check raises never stops
        the batch; its id lands in `failed` and the rest proceed.

        Args:
            runtime_backend: Target backend, or `None` for the default.
            source_ids: The sources to check, in check order.

        Returns:
            ``{"checked": <int>, "failed": [<source_id>, ...]}`` -- the
            aggregate the screen's single end-of-batch toast reads from.
        """
        checked = 0
        failed: list[Any] = []
        for source_id in source_ids:
            try:
                await self.check_now(
                    runtime_backend=runtime_backend, source_id=source_id
                )
            except Exception:
                logger.opt(exception=True).debug(
                    f"Refresh-all: check failed for source {source_id}."
                )
                failed.append(source_id)
            else:
                checked += 1
        return {"checked": checked, "failed": failed}

    async def import_opml(
        self, *, runtime_backend: str | None = None, xml_text: str
    ) -> dict[str, Any]:
        """Import watchlist sources from an OPML document.

        Args:
            runtime_backend: Target backend (``local`` or ``server``).
            xml_text: Raw OPML XML string.

        Returns:
            Summary with the number of created sources and their records.
        """
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.import_opml(runtime_backend=backend, xml_text=xml_text)
        )
        return dict(result)

    async def export_opml(self, *, runtime_backend: str | None = None) -> str:
        """Export watchlist sources as an OPML document.

        Args:
            runtime_backend: Target backend (``local`` or ``server``).

        Returns:
            OPML XML string for the retrieved sources.
        """
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.export_opml(runtime_backend=backend)
        )
        return str(result)

    async def list_alert_rules(
        self, *, runtime_backend: str | None = None, **kwargs: Any
    ) -> list[dict[str, Any]]:
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.list_alert_rules(runtime_backend=backend, **kwargs)
        )
        return [dict(item) for item in list(result or [])]

    async def save_alert_rule(
        self, *, runtime_backend: str | None = None, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Create or update an alert rule through the scope service.

        Args:
            runtime_backend: Target backend (``local`` or ``server``).
            payload: Alert rule fields. Presence of ``id`` or ``rule_id``
                selects the update path.

        Returns:
            Created or updated alert rule record.
        """
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.save_alert_rule(runtime_backend=backend, payload=payload)
        )
        return dict(result)

    async def delete_alert_rule(
        self, *, runtime_backend: str | None = None, rule_id: Any
    ) -> dict[str, Any]:
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.delete_alert_rule(
                runtime_backend=backend, rule_id=rule_id
            )
        )
        return dict(result)

    async def delete_run(
        self, *, runtime_backend: str | None = None, run_id: Any
    ) -> dict[str, Any]:
        """Delete a watchlist run if the backend supports it."""
        backend = self._normalize_backend(runtime_backend)
        if self.scope_service is None:
            raise ValueError("Watchlist scope service is unavailable.")
        method = getattr(self.scope_service, "delete_run", None)
        if not callable(method):
            raise NotImplementedError(
                "Run deletion is not supported by the current backend."
            )
        result = await self._maybe_await(method(runtime_backend=backend, run_id=run_id))
        return dict(result)

    async def get_item_status(
        self,
        *,
        runtime_backend: str | None = None,
        item_id: Any,
    ) -> str:
        """Read one content item's current status from the active backend.

        Args:
            runtime_backend: Target backend (``local`` or ``server``).
            item_id: Item identifier, namespaced or bare.

        Returns:
            The item's current status.

        Raises:
            ValueError: If no scope service is configured.
            NotImplementedError: If the active backend exposes no single-item
                status read. Callers guarding a destructive write must treat
                this as a refusal, not as a green light -- there is no safe
                fallback, since inferring the status from a paged listing is
                exactly the bug this method exists to remove.
        """
        backend = self._normalize_backend(runtime_backend)
        if self.scope_service is None:
            raise ValueError("Watchlist scope service is unavailable.")
        method = getattr(self.scope_service, "get_item_status", None)
        if not callable(method):
            raise NotImplementedError(
                "Item status reads are not supported by the current backend."
            )
        result = await self._maybe_await(
            method(runtime_backend=backend, item_id=item_id)
        )
        return str(result)

    async def get_item_content(
        self,
        *,
        runtime_backend: str | None = None,
        item_id: Any,
    ) -> str | None:
        """Read one content item's full body text from the active backend.

        TASK-15464 counterpart to `get_item_status` above -- same shape,
        except the return is `Optional[str]` rather than coerced to `str`:
        `None` is a real, non-exceptional answer here (see
        `SubscriptionsDB.get_item_content`'s docstring), not an absence to
        paper over.

        Args:
            runtime_backend: Target backend (``local`` or ``server``).
            item_id: Item identifier, namespaced or bare.

        Returns:
            The stored content, or `None` if no row has this id or its
            content is itself NULL.

        Raises:
            ValueError: If no scope service is configured.
            NotImplementedError: If the active backend exposes no
                single-item content read.
        """
        backend = self._normalize_backend(runtime_backend)
        if self.scope_service is None:
            raise ValueError("Watchlist scope service is unavailable.")
        method = getattr(self.scope_service, "get_item_content", None)
        if not callable(method):
            raise NotImplementedError(
                "Item content reads are not supported by the current backend."
            )
        return await self._maybe_await(method(runtime_backend=backend, item_id=item_id))

    async def update_item_status(
        self,
        *,
        runtime_backend: str | None = None,
        item_id: Any,
        status: str,
    ) -> dict[str, Any]:
        """Update the status of a watchlist content item."""
        backend = self._normalize_backend(runtime_backend)
        if self.scope_service is None:
            raise ValueError("Watchlist scope service is unavailable.")
        for method_name in ("update_item", "update_item_status", "mark_item_status"):
            method = getattr(self.scope_service, method_name, None)
            if callable(method):
                if method_name == "mark_item_status":
                    result = await self._maybe_await(
                        method(item_id=item_id, status=status)
                    )
                else:
                    result = await self._maybe_await(
                        method(runtime_backend=backend, item_id=item_id, status=status)
                    )
                return dict(result)
        raise NotImplementedError(
            "Item status updates are not supported by the current backend."
        )

    async def mark_all_read(
        self, *, runtime_backend: str | None = None, **kwargs: Any
    ) -> list[int]:
        """Mark every new item in scope reviewed; return the affected ids.

        The ids are the undo batch — pass them to `restore_items_new` to
        revert. Scope kwargs (``source_id``/``watchlist_id``/
        ``unassigned_only``) forward to the scope service untouched.
        """
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.mark_all_read(runtime_backend=backend, **kwargs)
        )
        return [int(item_id) for item_id in list(result or [])]

    async def restore_ignored_item(self, *, runtime_backend: str, item_id: Any) -> bool:
        """Restore an ignored article through the authorized local service."""
        return await self._maybe_await(
            self.scope_service.restore_ignored_item(
                runtime_backend=self._normalize_backend(runtime_backend),
                item_id=item_id,
            )
        )

    async def restore_items_new(
        self, *, runtime_backend: str | None = None, item_ids: list[Any]
    ) -> int:
        """Move the given ids back to new — the undo half of `mark_all_read`."""
        backend = self._normalize_backend(runtime_backend)
        result = await self._maybe_await(
            self.scope_service.restore_items_new(
                runtime_backend=backend, item_ids=item_ids
            )
        )
        return int(result)

    async def set_item_flagged(
        self, *, runtime_backend: str | None = None, item_id: Any, flagged: bool
    ) -> None:
        """Star or unstar one item (TASK-3072 plan task 7).

        The write behind the reader's `s` key and Star button; the id
        forwards untouched (the scope service denamespaces it, exactly as
        `update_item_status`'s does).

        Args:
            runtime_backend: Target backend, or `None` for the configured
                default; normalized by `_normalize_backend`.
            item_id: Item identifier, namespaced
                (``local:watchlist_item:7``) or bare.
            flagged: `True` to star the item, `False` to unstar it.
        """
        backend = self._normalize_backend(runtime_backend)
        await self._maybe_await(
            self.scope_service.set_item_flagged(
                runtime_backend=backend, item_id=item_id, flagged=bool(flagged)
            )
        )

    async def _safe_list(self, method_name: str, **kwargs: Any) -> list[dict[str, Any]]:
        """Call a scope-service list method if it exists, otherwise return []."""
        if self.scope_service is None:
            return []
        method = getattr(self.scope_service, method_name, None)
        if not callable(method):
            return []
        try:
            result = await self._maybe_await(method(**kwargs))
        except Exception:
            logger.opt(exception=True).debug(
                f"Watchlists overview could not call {method_name}."
            )
            return []
        if isinstance(result, dict):
            return [dict(item) for item in list(result.get("items") or [])]
        return [dict(item) for item in list(result or [])]

    async def get_overview_data(
        self, *, runtime_backend: str | None = None
    ) -> dict[str, Any]:
        """Return derived metrics for the Watchlists overview dashboard.

        Aggregates counts from sources, items, runs, and alert rules. Keeps
        the query cheap by limiting each list call to 100 records.

        Args:
            runtime_backend: Target backend (``local`` or ``server``).

        Returns:
            Dict with total/active/error source counts, total/new item counts,
            latest run status, recent failed runs, and active alert rule count.
        """
        backend = self._normalize_backend(runtime_backend)
        if self.scope_service is None:
            return {
                "total_sources": 0,
                "active_sources": 0,
                "sources_in_error": 0,
                "total_items": 0,
                "new_items": 0,
                # Review finding I1: NOT `None` -- `scope_service` missing
                # is "the feature isn't wired up," a different condition
                # from a healthy watchlist that simply has zero runs (the
                # genuine `None`/"no runs yet" case below, TASK-2313 AC#2).
                # See `NOT_CONFIGURED_STATUS`'s class-level docstring.
                "latest_run_status": self.NOT_CONFIGURED_STATUS,
                "failed_runs": [],
                "active_alert_rules": 0,
            }

        sources = await self.list_sources(runtime_backend=backend, limit=100)
        items = await self._safe_list("list_items", runtime_backend=backend, limit=100)
        runs = await self._safe_list("list_runs", runtime_backend=backend, limit=100)
        rules = await self._safe_list("list_alert_rules", runtime_backend=backend)

        total_sources = len(sources)
        active_sources = sum(1 for s in sources if s.get("active"))
        # TASK-1090: `status` alone is a key no watchlists normalizer emits --
        # they publish `status_summary`, whose error form carries a count
        # (`error (3)`). This counter therefore read 0 however many sources
        # were failing, so the "Sources in error" card on the Overview was a
        # permanent zero. Same resolution and same fallback as
        # `SourcesPane.source_status_text`.
        # `paused` counts as in-error too (task-2050 review), for the same
        # reason it stays in the Sources pane's Error filter bucket: an
        # auto-paused source failed PAST the threshold -- the most broken
        # state there is -- and its `status_summary` now reads "paused"
        # rather than "error (N)". Excluding it would make the Overview's
        # error card DROP the moment a failing source finally trips
        # auto-pause.
        sources_in_error = 0
        for s in sources:
            status = str(s.get("status_summary") or s.get("status") or "").lower()
            if status.startswith("error") or status == "paused":
                sources_in_error += 1
        total_items = len(items)
        new_items = sum(
            1 for item in items if str(item.get("status") or "").lower() == "new"
        )

        # TASK-2313, AC#2: `None`, not "unavailable" -- see the identical
        # note on the degraded-state dict above.
        latest_run_status = None
        if runs:
            latest = runs[0]
            latest_run_status = str(latest.get("status") or "unknown")

        failed_runs = [
            {
                "id": run.get("id"),
                "source_title": run.get("source_title")
                or run.get("source_name")
                or "Untitled",
                "status": run.get("status") or "failed",
                "error_msg": run.get("error_msg") or run.get("error") or "",
            }
            for run in runs
            if str(run.get("status") or "").lower() in {"failed", "error"}
        ][:10]

        active_alert_rules = sum(1 for rule in rules if rule.get("enabled"))

        return {
            "total_sources": total_sources,
            "active_sources": active_sources,
            "sources_in_error": sources_in_error,
            "total_items": total_items,
            "new_items": new_items,
            "latest_run_status": latest_run_status,
            "failed_runs": failed_runs,
            "active_alert_rules": active_alert_rules,
        }

    def list_unsupported_capabilities(
        self, *, runtime_backend: str | None = None
    ) -> list[dict[str, Any]]:
        backend = self._normalize_backend(runtime_backend)
        method = getattr(self.scope_service, "list_unsupported_capabilities", None)
        if callable(method):
            return list(method(runtime_backend=backend))
        return []
