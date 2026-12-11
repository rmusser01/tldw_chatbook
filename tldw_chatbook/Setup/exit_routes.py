"""Where finishing or leaving setup may land.

TASK-34100.20 (ADR-217, spec §4.7): exit-route data lives in the Textual-free
setup core, beside the tracks it is keyed by.
"""

from __future__ import annotations

from collections.abc import Mapping

from tldw_chatbook.Setup.tracks import (
    STEP_APPEARANCE,
    STEP_MODEL,
    STEP_PROTECT,
    STEP_PROVIDER,
    STEP_SPEECH,
    STEP_SUMMARY,
    STEP_TOOLS,
    STEP_VOICE,
    STEP_WELCOME,
)

REQUIRED_STEP_MANUAL_SETTINGS_CATEGORIES: Mapping[str, str] = {
    STEP_WELCOME: "diagnostics",
    STEP_PROVIDER: "providers-models",
    STEP_MODEL: "providers-models",
    STEP_VOICE: "speech-tts",
    STEP_SPEECH: "speech-tts",
    STEP_TOOLS: "advanced-config",
    STEP_APPEARANCE: "appearance",
    STEP_PROTECT: "privacy-security",
    STEP_SUMMARY: "diagnostics",
}
