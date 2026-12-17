"""Lab result builders shared by the Chunking Lab tests.

Kept out of `test_lab_state.py`, which imports hypothesis at module level: the UI
fast lane installs no hypothesis, so a laned UI test that imported this helper
from there failed with ModuleNotFoundError (TASK-47511).
"""

from tldw_chatbook.Chunking.lab_models import ExecutionReport, RunRequest, RunResult


def _completed(request: RunRequest, text: str = "chunk") -> RunResult:
    return RunResult(
        request=request,
        status="completed",
        report=ExecutionReport(
            chunks=(
                {
                    "text": text,
                    "metadata": {},
                    "provenance": {},
                    "span": None,
                },
            ),
            transformed_text=text,
        ),
        started_at="2026-09-04T00:00:00Z",
        finished_at="2026-09-04T00:00:01Z",
        elapsed_ms=1.0,
        error=None,
    )
