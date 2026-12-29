"""The lazy subscription settings getter forwards to the real config."""

import pytest


@pytest.mark.parametrize(
    "args,kwargs",
    [
        (("subscriptions",), {}),
        (("subscriptions.auto_pause_after_failures", None), {}),
        (("subscriptions", "auto_pause_after_failures", None), {}),
        (
            (),
            {
                "section": "subscriptions",
                "key": "auto_pause_after_failures",
                "default": 7,
            },
        ),
    ],
)
def test_subscription_getter_forwards_exact_call(monkeypatch, args, kwargs):
    from tldw_chatbook import config
    from tldw_chatbook.DB import Subscriptions_DB as subscriptions

    observed = []
    answer = object()

    def actual(*received, **keywords):
        observed.append((received, keywords))
        return answer

    monkeypatch.setattr(config, "get_cli_setting", actual)
    assert subscriptions.get_cli_setting(*args, **kwargs) is answer
    assert observed == [(args, kwargs)]


def test_subscription_getter_preserves_native_exception(monkeypatch):
    from tldw_chatbook import config
    from tldw_chatbook.DB import Subscriptions_DB as subscriptions

    failure = RuntimeError("native-config-refusal")

    def actual(*args, **kwargs):
        raise failure

    monkeypatch.setattr(config, "get_cli_setting", actual)
    with pytest.raises(RuntimeError) as caught:
        subscriptions.get_cli_setting("subscriptions", "auto_pause_after_failures", 10)
    assert caught.value is failure
