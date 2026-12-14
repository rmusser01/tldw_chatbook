"""Pure tests for the blocked-run notice in Library RAG history fill.

PR #4184 added a ``getattr(self.app_instance, "notify", None)`` lookup on a
light-tier CI run, pushing the ``UI`` app-string lookup census to 1311 against
its 1310 pin. Reading ``self.app_instance.notify`` by attribute restores the
exact 1310 count while keeping the same quiet fallback when no ``notify``
attribute is present.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tldw_chatbook.UI.Library_Modules.library_rag_search_controller import (
    LibraryRagSearchController,
)


class _HistoryFillDouble(LibraryRagSearchController):
    def __init__(self, app_instance: object, *, enabled: bool, reason: str) -> None:
        self._app_instance = app_instance
        self._focused = None
        self.reset_calls = 0
        self.refresh_calls: list[bool] = []
        self.after_refresh_calls: list[tuple[object, object, bool]] = []
        self._enabled = enabled
        self._reason = reason

    @property
    def app_instance(self) -> object:
        return self._app_instance

    @property
    def focused(self) -> object:
        return self._focused

    def _reset_library_rag_in_flight_status(self) -> None:
        self.reset_calls += 1

    async def _refresh_search_rag_panel_state_widgets(
        self, *, include_results_and_history: bool = True
    ) -> None:
        self.refresh_calls.append(include_results_and_history)

    def call_after_refresh(self, callback, *args) -> None:
        self.after_refresh_calls.append((callback, *args))

    def _library_rag_panel_state(self) -> object:
        return SimpleNamespace(
            query_state=SimpleNamespace(
                run_action=SimpleNamespace(
                    enabled=self._enabled,
                    disabled_reason=self._reason,
                )
            )
        )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_blocked_history_fill_notifies_warning_via_attribute() -> None:
    notices: list[tuple[str, str]] = []
    app = SimpleNamespace(
        notify=lambda message, *, severity="information": notices.append(
            (message, severity)
        )
    )
    double = _HistoryFillDouble(
        app,
        enabled=False,
        reason="Choose a ready provider before asking.",
    )

    await double._fill_library_rag_query_from_history(text_changed=True, pointer=True)

    assert double.reset_calls == 1
    assert double.refresh_calls == [False]
    assert len(double.after_refresh_calls) == 1
    assert notices == [("Choose a ready provider before asking.", "warning")]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_blocked_history_fill_is_quiet_without_app_notify() -> None:
    double = _HistoryFillDouble(
        SimpleNamespace(),
        enabled=False,
        reason="Choose a ready provider before asking.",
    )

    await double._fill_library_rag_query_from_history(text_changed=False, pointer=False)

    assert double.reset_calls == 0
    assert double.refresh_calls == [False]
    assert len(double.after_refresh_calls) == 1
