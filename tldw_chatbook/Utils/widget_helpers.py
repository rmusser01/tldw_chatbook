# widget_helpers.py
# Common widget utilities for the application
#
from textual.app import ComposeResult
from textual.containers import Container, Vertical, Horizontal
from textual.widgets import Static, Button, Label
from textual.message import Message
from textual.widget import Widget
from typing import Optional, List

from tldw_chatbook.TTS.omnivoice_artifact_catalog import (  # noqa: E402
    missing_omnivoice_modules,
)


class FeatureNotAvailableDialog(Container):
    """A dialog widget to show when optional features are not available."""

    DEFAULT_CSS = """
    FeatureNotAvailableDialog {
        width: 70;
        height: auto;
        background: $panel;
        border: thick $primary;
        align: center middle;
        layer: dialog;
        padding: 2 4;
    }
    
    FeatureNotAvailableDialog > Vertical {
        width: 100%;
        height: auto;
    }
    
    FeatureNotAvailableDialog .dialog-title {
        text-align: center;
        color: $warning;
        text-style: bold;
        margin-bottom: 1;
    }
    
    FeatureNotAvailableDialog .dialog-message {
        margin-bottom: 1;
    }
    
    FeatureNotAvailableDialog .install-command {
        background: $boost;
        padding: 1 2;
        margin: 1 0;
        border: solid $primary;
    }
    
    FeatureNotAvailableDialog .button-container {
        dock: bottom;
        align: center middle;
        height: 3;
        margin-top: 1;
    }
    
    FeatureNotAvailableDialog Button {
        margin: 0 1;
    }
    """

    class Dismissed(Message):
        """Message sent when dialog is dismissed."""

        pass

    def __init__(
        self,
        feature_name: str,
        missing_deps: List[str],
        install_command: str,
        additional_info: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.feature_name = feature_name
        self.missing_deps = missing_deps
        self.install_command = install_command
        self.additional_info = additional_info

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label(
                f"Feature Not Available: {self.feature_name}", classes="dialog-title"
            )

            if len(self.missing_deps) == 1:
                yield Static(
                    f"The required dependency '{self.missing_deps[0]}' is not installed.",
                    classes="dialog-message",
                )
            else:
                deps_text = ", ".join(f"'{dep}'" for dep in self.missing_deps[:-1])
                deps_text += f" and '{self.missing_deps[-1]}'"
                yield Static(
                    f"The required dependencies {deps_text} are not installed.",
                    classes="dialog-message",
                )

            yield Static(
                "To install the missing dependencies, run:", classes="dialog-message"
            )
            yield Static(self.install_command, classes="install-command", markup=False)

            if self.additional_info:
                yield Static(self.additional_info, classes="dialog-message", markup=False)

            with Horizontal(classes="button-container"):
                yield Button("Copy Command", variant="primary", id="copy-command")
                yield Button("OK", variant="default", id="dismiss")

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        """Copy the install command or dismiss the missing-feature dialog.

        Args:
            event: Button press identifying the requested dialog action.
        """
        if event.button.id == "copy-command":
            from .install_clipboard import copy_install_command

            event.stop()
            await copy_install_command(self, self.install_command)
        elif event.button.id == "dismiss":
            self.post_message(self.Dismissed())
            self.remove()


def show_feature_alert(
    parent,
    feature_name: str,
    feature_key: str,
    extra_name: str,
    additional_info: Optional[str] = None,
    missing_deps: Optional[List[str]] = None,
) -> None:
    """
    Show a standardized alert dialog for missing features.

    Args:
        parent: The parent widget (usually self)
        feature_name: Human-readable feature name
        feature_key: Key in DEPENDENCIES_AVAILABLE dict
        extra_name: Name of the pip extra to install
        additional_info: Optional additional information to display
        missing_deps: Optional list of specific missing dependencies
    """
    from .optional_deps import DEPENDENCIES_AVAILABLE

    # Check if already available (in case it was installed since startup).
    # A raw read is safe here (TASK-25704): the caller has already decided the
    # feature is missing, so only a True -- positively established by a
    # checker -- changes anything. An unprobed False just lets the alert show.
    if DEPENDENCIES_AVAILABLE.get(feature_key, False):
        return

    # Default missing deps if not provided
    if missing_deps is None:
        missing_deps = [extra_name]

    # Standard install command
    install_command = f'pip install "tldw_chatbook[{extra_name}]"'

    # For development installs
    if additional_info is None and extra_name in [
        "embeddings_rag",
        "websearch",
        "pdf",
        "ebook",
    ]:
        additional_info = (
            f'For development installations, use: pip install -e ".[{extra_name}]"'
        )

    dialog = FeatureNotAvailableDialog(
        feature_name=feature_name,
        missing_deps=missing_deps,
        install_command=install_command,
        additional_info=additional_info,
    )

    parent.mount(dialog)


# Feature-specific alert functions for common cases


def alert_embeddings_not_available(parent) -> None:
    """Show alert for missing embeddings/RAG dependencies."""
    from ..Library.ingest_capabilities import _module_present
    from .optional_deps import EMBEDDINGS_RAG_REQUIRED_MODULES

    # find_spec probes, not DEPENDENCIES_AVAILABLE: those flags stay False
    # until a checker runs, which would list installed packages (TASK-25704).
    missing = [
        dep for dep in EMBEDDINGS_RAG_REQUIRED_MODULES if not _module_present(dep)
    ]

    show_feature_alert(
        parent,
        feature_name="Embeddings & RAG",
        feature_key="embeddings_rag",
        extra_name="embeddings_rag",
        missing_deps=missing if missing else ["embeddings_rag"],
        additional_info="This feature requires PyTorch and other ML libraries. Installation may take several minutes.",
    )


def alert_web_server_not_available(parent) -> None:
    """Show alert for missing web server dependencies."""
    show_feature_alert(
        parent,
        feature_name="Web Server",
        feature_key="web",
        extra_name="web",
        missing_deps=["textual-serve"],
        additional_info="After installation, restart the application and use --serve to run in web mode.",
    )


def alert_pdf_not_available(parent) -> None:
    """Show alert for missing PDF processing dependencies."""
    show_feature_alert(
        parent,
        feature_name="PDF Processing",
        feature_key="pdf_processing",
        extra_name="pdf",
        missing_deps=["pymupdf"],
    )


def alert_audio_not_available(parent) -> None:
    """Show alert for missing audio processing dependencies."""
    from ..Library.ingest_capabilities import _module_present

    # find_spec probes, not the lazily populated registry (TASK-25704).
    missing = [
        package
        for package in ("soundfile", "faster-whisper")
        if not _module_present(package)
    ]

    show_feature_alert(
        parent,
        feature_name="Audio Processing",
        feature_key="audio_processing",
        extra_name="audio",
        missing_deps=missing if missing else ["audio"],
        additional_info="For YouTube downloads, yt-dlp is also required. FFmpeg must be installed separately.",
    )


def alert_local_llm_not_available(parent) -> None:
    """Show alert for missing local LLM dependencies."""
    import sys

    if sys.platform == "darwin":
        extra = "local_mlx"
        info = "MLX-LM is optimized for Apple Silicon Macs."
    else:
        extra = "local_vllm"
        info = "vLLM requires a CUDA-capable GPU."

    show_feature_alert(
        parent,
        feature_name="Local LLM",
        feature_key="local_llm",
        extra_name=extra,
        additional_info=info,
    )


def alert_ocr_not_available(parent) -> None:
    """Show alert for missing OCR dependencies."""
    show_feature_alert(
        parent,
        feature_name="OCR Processing",
        feature_key="ocr_processing",
        extra_name="ocr_docext",
        additional_info="Multiple OCR backends are available. At least one is required.",
    )


def alert_voice_cloning_not_available(parent: Widget) -> None:
    """Show alert when no local voice-cloning backend is installed.

    Voice cloning runs on OmniVoice, Higgs Audio or Chatterbox -- never on
    Kokoro -- so the alert recommends the lightest cloning backend (OmniVoice:
    CPU ONNX, no torch) and names the alternatives.

    Args:
        parent: The widget showing the alert.
    """
    show_feature_alert(
        parent,
        feature_name="Voice Cloning",
        feature_key="voice_cloning",
        extra_name="omnivoice_tts",
        missing_deps=missing_omnivoice_modules() or ["omnivoice_tts"],
        additional_info=(
            "Voice cloning needs one local backend: OmniVoice (the command "
            "above; CPU-only), Higgs Audio (pip extra higgs_tts) or Chatterbox "
            "(pip extra chatterbox)."
        ),
    )


def alert_subscriptions_not_available(parent) -> None:
    """Show alert for missing subscriptions dependencies."""
    from ..Library.ingest_capabilities import _module_present
    from .optional_deps import OPTIONAL_FEATURES

    # Read the packages from the feature gate rather than repeating them, and
    # resolve them with the same helper the gate uses, so this alert cannot
    # disagree with the availability check that produced it.
    #
    # The list here used to be hardcoded as markdown/schedule/feedparser/
    # defusedxml -- three of which the code never imports -- while omitting
    # beautifulsoup4, the one package whose absence actually breaks Watchlists.
    # It told users to install the wrong things (TASK-1221). Note the gate keys
    # on PyPI names ("beautifulsoup4"), which do not match either the import
    # name ("bs4") or the lazily-populated DEPENDENCIES_AVAILABLE keys, so a
    # plain dict lookup here would report installed packages as missing.
    missing = [
        dep
        for dep in OPTIONAL_FEATURES["subscriptions"].package_dependencies
        if not _module_present(dep)
    ]

    show_feature_alert(
        parent,
        feature_name="Subscriptions & RSS",
        feature_key="subscriptions",
        extra_name="subscriptions",
        missing_deps=missing if missing else ["subscriptions"],
    )


def check_feature_availability(feature_key: str) -> bool:
    """
    Check if a feature is available and return bool.

    Trusts a True in DEPENDENCIES_AVAILABLE and otherwise falls back to a
    memoised find_spec probe, because the registry's False also means "not
    checked yet" (TASK-25704).

    Limit: the probe resolves a key only when it is an import name (``numpy``,
    ``yt_dlp``), an umbrella that ``Library.ingest_capabilities`` mirrors
    (``pdf_processing``, ``ebook_processing``, ``audio_processing``,
    ``video_processing``, ``image_ocr``), or an extra whose PyPI names map to
    import names (``embeddings_rag``). For any other key, the fallback probes
    a module that does not exist, so it returns the unprobed default (False
    while nothing has run that key's checker) even when the feature is
    installed:

    - flags only their ``optional_deps`` checker defines: ``local_llm``,
      ``tts_processing``, ``stt_processing``, ``ocr_processing``,
      ``image_processing``, ``svg_rendering``, ``chinese_chunking``,
      ``japanese_chunking``, ``token_chunking``;
    - keys whose import name differs: ``pillow`` (imports as ``PIL``),
      ``nemo_toolkit`` (imports as ``nemo``), ``qwen2audio`` (its checker
      imports ``qwen2_audio``), ``scikit-learn`` (imports as ``sklearn``);
    - extras with a PyPI name that does not map to its import name:
      ``chunker`` (``scikit-learn`` imports as ``sklearn``) and
      ``chatterbox`` (``chatterbox-tts`` imports as ``chatterbox``).

    ``higgs_tts`` resolves through its extra's packages rather than the
    ``boson_multimodal`` module its checker imports, so the two can disagree.
    For all of these, call the feature's own probe. Nothing in the app calls
    this function (2026-12).
    """
    from ..Library.ingest_capabilities import _is_installed

    return _is_installed(feature_key)
