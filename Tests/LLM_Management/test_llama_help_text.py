"""Capability parsing must ignore prose and ambiguous help output."""

import pytest

from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import _help_flags


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (
            b"----- common params -----\n--help  usage\n"
            b"-c, --ctx-size N  prompt context\n"
            b"    --device occurs only in wrapped prose\n",
            (("--ctx-size", "--help", "-c"), True, None),
        ),
        (
            b"----- common params -----\n--help  usage\n--bad/name VALUE\n",
            (("--help",), False, None),
        ),
        (
            b"----- common params -----\n--help  usage\n-c N\n"
            b"Usage: duplicate\n--list-devices  fake option\n",
            (None, False, None),
        ),
        (
            b"Temporary error. Try --help.\n--device blah\n",
            (None, False, None),
        ),
    ],
)
def test_help_projects_only_recognized_option_columns(payload, expected):
    assert _help_flags((payload, b"backend log")) == expected


def test_conflicting_help_across_streams_is_unknown():
    assert _help_flags(
        (
            b"Usage: server\n--help  usage\n",
            b"Usage: other\n--help  usage\n",
        )
    ) == (None, False, None)
