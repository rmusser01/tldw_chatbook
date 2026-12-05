"""One-time consent modal for the startup model catalog refresh (ADR-020).

TASK-34100.10 AC#7: the question used to name a fixed list of seven cloud
providers and promise "your configured API keys" even when none was set (it
appeared right after Skip). It now names the providers the startup pass would
really reach with a key (``startup_refresh_scope``), and the app does not ask
at all when there are none.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from loguru import logger
from textual import on
from textual.app import ComposeResult
from textual.containers import HorizontalGroup, VerticalGroup
from textual.screen import ModalScreen
from textual.widgets import Button, Static

if TYPE_CHECKING:
    from tldw_chatbook.LLM_Provider_Catalog.local_llm_provider_catalog_service import (
        StartupRefreshScope,
    )

_ALLOW_ONCE = (
    "Allow this once and it stays on until you turn it off in Settings. "
    "Nothing is checked until you say yes."
)


def consent_copy(scope: "StartupRefreshScope | None") -> str:
    """The modal's explanation for ``scope`` (no scope: the generic wording).

    Args:
        scope: The providers the startup pass would fetch, or None.

    Returns:
        Plain text; provider names are list keys, not markup.
    """
    if scope is None or not scope.keyed:
        lead = (
            "tldw can fetch up-to-date model lists from your configured cloud "
            "providers at startup. This contacts those endpoints over the "
            "network using your API keys."
        )
    else:
        lead = (
            "tldw can fetch up-to-date model lists at startup from the cloud "
            f"providers you have keys for: {', '.join(scope.keyed)}. This "
            "contacts those endpoints over the network using your API keys."
        )
    if scope is not None and scope.public:
        names = ", ".join(scope.public)
        lead += f" {names}'s public model list is checked too; no key is sent."
    return f"{lead}\n\n{_ALLOW_ONCE}"


def consent_scope(app: Any) -> "StartupRefreshScope":
    """What the startup pass would fetch now; empty when it can't be told.

    Args:
        app: The running app, which owns the catalog service.

    Returns:
        The scope, or an empty one on any failure (then nothing is asked).
    """
    from tldw_chatbook.LLM_Provider_Catalog.local_llm_provider_catalog_service import (
        StartupRefreshScope,
    )

    try:
        from tldw_chatbook.config import load_settings
        from tldw_chatbook.LLM_Provider_Catalog.model_catalog_settings import (
            load_model_catalog_settings,
        )

        return app.local_llm_provider_catalog_service.startup_refresh_scope(
            catalog_settings=load_model_catalog_settings(load_settings())
        )
    except Exception as exc:  # noqa: BLE001 - an unknown scope asks nothing
        # No traceback: the log sink runs with diagnose=True (frame locals).
        logger.error(
            f"Model catalog consent scope failed (error_type={type(exc).__name__})"
        )
        return StartupRefreshScope()


class ModelCatalogConsentModal(ModalScreen[bool]):
    """Ask, once, before the app contacts cloud providers for model lists.

    Dismisses with True (user allows the online check) or False (stay
    offline). The answer is persisted by the caller; this modal only
    collects it.

    Args:
        scope: The providers the startup pass would fetch, named in the copy.
    """

    BINDINGS = [("escape", "dismiss(False)", "Don't check")]
    BUNDLED_CSS = """
    ModelCatalogConsentModal {
        align: center middle;
        background: $background 75%;
    }

    #model-catalog-consent-dialog {
        width: 72;
        height: auto;
        background: $panel;
        border: round $accent;
        padding: 1 2;
    }

    #model-catalog-consent-title {
        text-style: bold;
        margin-bottom: 1;
    }

    #model-catalog-consent-copy {
        height: auto;
        margin-bottom: 1;
    }

    #model-catalog-consent-actions {
        height: 3;
        align-horizontal: right;
    }

    #model-catalog-consent-actions Button {
        min-width: 16;
        height: 3;
        border: none;
        margin-left: 1;
    }
    """

    def __init__(self, scope: "StartupRefreshScope | None" = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.scope = scope

    def compose(self) -> ComposeResult:
        """Build the dialog: title, explanatory copy, and action buttons."""
        with VerticalGroup(id="model-catalog-consent-dialog"):
            yield Static(
                "Check model lists online?",
                id="model-catalog-consent-title",
            )
            yield Static(
                consent_copy(self.scope),
                id="model-catalog-consent-copy",
                markup=False,
            )
            with HorizontalGroup(id="model-catalog-consent-actions"):
                yield Button(
                    "Don't check",
                    id="model-catalog-consent-deny",
                    variant="default",
                )
                yield Button(
                    "Check online",
                    id="model-catalog-consent-allow",
                    variant="primary",
                )

    @on(Button.Pressed, "#model-catalog-consent-allow")
    def _allow(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#model-catalog-consent-deny")
    def _deny(self) -> None:
        self.dismiss(False)
