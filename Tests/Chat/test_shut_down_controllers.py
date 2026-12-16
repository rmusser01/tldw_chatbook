"""``shut_down_controllers`` reports a failed shutdown exactly once (TASK-45910)."""

import pytest

from Tests.Chat.conftest import shut_down_controllers


class _FailsBeforeBeginShutdown:
    """A controller whose shutdown raises before ``begin_shutdown``.

    The real ``shutdown()`` can fail in ``_code_review.close()`` or the review
    ledger step, before ``begin_shutdown`` sets ``_disposed``.
    """

    def __init__(self):
        self._disposed = False
        self.calls = 0

    async def shutdown(self):
        self.calls += 1
        raise RuntimeError("review close failed")


@pytest.mark.asyncio
async def test_an_early_shutdown_failure_is_raised_once_and_not_retried():
    controller = _FailsBeforeBeginShutdown()
    built = [controller]

    # owned_store's teardown call: the failure itself, not "left running".
    with pytest.raises(BaseExceptionGroup) as raised:
        await shut_down_controllers(built)
    assert [str(error) for error in raised.value.exceptions] == ["review close failed"]

    # shut_down_console_controllers' later teardown call: no retry, no report.
    await shut_down_controllers(built)
    assert controller.calls == 1
