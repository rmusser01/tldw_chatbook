"""First-use Console services must not consume the boot budget (ADR-097)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "code",
    [
        """
import sys
from tldw_chatbook.Provider_Contract import provider_endpoint_contract as contract

for key, base, expected in (
    ('openai', 'https://api.openai.com/v1', 'https://api.openai.com/v1/chat/completions'),
    ('local_llamacpp', 'http://127.0.0.1:8080', 'http://127.0.0.1:8080/v1/chat/completions'),
):
    resolution = contract.resolve_provider_endpoint(key, base)
    assert not resolution.errors, resolution.errors
    assert resolution.chat_url == expected
for name in (
    'tldw_chatbook.Provider_Contract.provider_setup_facts',
    'tldw_chatbook.Chat.provider_setup_facts',
):
    assert name not in sys.modules, name
from tldw_chatbook.Provider_Contract import provider_setup_facts as facts
assert facts.ROUTE_SUFFIXES is contract.ROUTE_SUFFIXES
base = 'https://api.z.ai/api/paas/v4'
assert contract.resolve_provider_endpoint('zai', base).chat_url == base + '/chat/completions'
assert facts.provider_setup_facts('zai').route_suffix == '/chat/completions'
""",
        """
import sys
from tldw_chatbook.UI.Console_Modules.environment import ConsoleEnvironmentController

jobs = []
controller = ConsoleEnvironmentController(
    run_worker=lambda *args, **kwargs: jobs.append(args),
    marshal_to_ui=lambda *args: None,
    workspace_root_accessor=lambda: '/unused-closed-rail',
    rail_open_accessor=lambda: False,
    on_snapshot=lambda snapshot: None,
)
controller.request_refresh(include_net=True)
controller.poll_tick()
assert not jobs
assert controller.snapshot.git.root == ''
for name in (
    'tldw_chatbook.Workspaces.environment_status',
    'tldw_chatbook.Workspaces.git_workspace',
):
    assert name not in sys.modules, name
""",
        """
import sys
from tldw_chatbook.UI.Navigation.vllm_handoff import (
    VllmConsoleIntent, owner_has_current_intent,
)

intent = VllmConsoleIntent('http://127.0.0.1:8000/v1/chat/completions', 'example/model', 1)
assert not owner_has_current_intent(object(), intent)
assert intent.generation == 1
assert 'tldw_chatbook.UI.LLM_Management.vllm_setup' not in sys.modules
""",
        """
import sys
from tldw_chatbook.Chat.provider_readiness import get_provider_readiness
import tldw_chatbook.LLM_Calls.LLM_API_Calls

assert get_provider_readiness('Ollama', {}, environ={}).ready
assert 'tldw_chatbook.LLM_Calls.anthropic_subscription' not in sys.modules
""",
        """
import sys
from tldw_chatbook.Chat.console_trace_custom_pii import (
    CustomPIIRuleset, redact_pii_value_with_custom_rules,
)

ruleset = CustomPIIRuleset(1, 'c1d3b183-3887-4f44-a811-9c68d1cb4911', ())
result = redact_pii_value_with_custom_rules('plain text', ruleset)
assert result.available and result.value == 'plain text'
assert 'tldw_chatbook.Chat.console_trace_regex_worker' not in sys.modules
""",
        """
import sys
import tldw_chatbook.UI.Screens.chat_screen

deferred = (
    'tldw_chatbook.Prompt_Management.prompt_draft_contract',
    'tldw_chatbook.Widgets.Console.console_prompt_draft_editor',
    'tldw_chatbook.Widgets.Console.console_prompt_draft_save_dialog',
)
assert not [name for name in deferred if name in sys.modules]

from tldw_chatbook.Widgets.Console.console_prompt_draft_editor import (
    ConsolePromptDraftEditor,
)
from tldw_chatbook.Widgets.Console.console_prompt_draft_save_dialog import (
    ConsolePromptDraftSaveDialog,
)
assert ConsolePromptDraftEditor.__name__ == 'ConsolePromptDraftEditor'
assert ConsolePromptDraftSaveDialog.__name__ == 'ConsolePromptDraftSaveDialog'
""",
        """
import sys
import tldw_chatbook.UI.Screens.chat_screen
import tldw_chatbook.UI.Console_Modules.message
import tldw_chatbook.UI.Console_Modules.wiring
from tldw_chatbook.Chat.console_chat_models import ConsoleChatMessage, ConsoleMessageRole
from tldw_chatbook.Widgets.Console.console_transcript import ConsoleTranscript

execution = 'tldw_chatbook.Chat.console_turn_resend'
assert execution not in sys.modules
row = ConsoleChatMessage(role=ConsoleMessageRole.USER, content='hello', status='failed')
transcript = ConsoleTranscript()
transcript._messages = [row]
assert 'resend' in [action.action_id for action in transcript._action_groups(row).primary]
assert execution not in sys.modules
""",
    ],
    ids=[
        "provider-endpoint-contract-avoids-setup-facts",
        "closed-environment-rail",
        "vllm-handoff-contract",
        "non-anthropic-readiness",
        "no-custom-pii-rules",
        "prompt-draft-modals",
        "resend-projection",
    ],
)
def test_console_services_load_only_on_first_use(tmp_path: Path, code: str) -> None:
    """Exercise boot-safe consumers without loading their interaction services.

    Args:
        tmp_path: Isolated profile root for the fresh Python process.
        code: Real consumer scenario and independently specified absent modules.
    """
    repo_root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "TLDW_CONFIG_PATH": str(tmp_path / "config.toml"),
        "TLDW_TEST_MODE": "1",
        "PYTHONPATH": str(repo_root),
    }
    env.pop("PYTEST_CURRENT_TEST", None)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
