"""App composition and shutdown for the local Watchlists listening transport."""

import asyncio

from loguru import logger

#: Enough to stop the player and save the position; never a whole speech request.
LISTENING_CLOSE_S = 5.0


def _abandon(app, listener):
    """Let the lock's thread end, and do not wait for the same close twice."""
    listener.abandon()
    app.article_listening_service = None


async def _close_listening(app):
    """Stop article listening within a bounded wait; return its failure, if any.

    A speech request already on the wire cannot be recalled, so quitting does not
    wait for it. Its audio is never attached, and the next listening session
    retires its reservation. A cancellation is held until the wait ends.
    """
    listener = vars(app).get("article_listening_service")
    if listener is None:
        return None
    closing = asyncio.ensure_future(listener.close())
    loop = asyncio.get_running_loop()
    deadline = loop.time() + LISTENING_CLOSE_S
    held = None
    while not closing.done() and (left := deadline - loop.time()) > 0:
        try:
            await asyncio.wait((closing,), timeout=left)
        except asyncio.CancelledError as cancelled:
            held = cancelled
    if not closing.done():
        _abandon(app, listener)
        logger.warning("Article listening is still finishing a request at exit")
        closing.add_done_callback(lambda task: task.cancelled() or task.exception())
        return held
    error = None if closing.cancelled() else closing.exception()
    if error is not None or closing.cancelled():
        _abandon(app, listener)
    if error is not None:
        logger.warning("Article listening close failed type={}", type(error).__name__)
    return held or error


async def close_listening_first(app, owners) -> None:
    """Stop listening, then the app's other owners; lose no error or cancellation."""
    from .Workspaces.project_index.runtime import close_index_first

    held = await _close_listening(app)
    try:
        await close_index_first(app, owners)
    except BaseException as error:
        if held is not None:
            error.add_note(f"Held article listening failure: {type(held).__name__}")
        raise
    if held is not None:
        raise held


def start_article_listening(app):
    """Install listening after the first frame; it loads nine modules (ADR-097)."""
    if app.exit_started():
        return
    listening = install_article_listening(app, app.subscriptions_db)
    app._publish_application_services()
    app._create_deferred_startup_task(
        listening.restore(), name="restore_article_listening"
    )


def install_article_listening(app, db):
    """Install a profile-bound transport without opening speech or touching audio files."""
    from .Subscriptions.article_listening_service import ArticleListeningService
    from .Subscriptions.article_listening_store import (
        ArticleListeningStore,
        ListeningConflict,
    )
    from tldw_chatbook.config import (
        get_cli_config_path,
        get_cli_setting,
        get_user_data_dir,
    )
    from .Subscriptions.article_listening_models import (
        ListeningAuthority,
        listening_profile_key,
    )

    selector, root = get_cli_config_path(), get_user_data_dir()
    profile = listening_profile_key(selector)

    def authorize():
        state, generation = app.runtime_policy.snapshot()
        if (
            state.active_source != "local"
            or get_cli_config_path() != selector
            or app.subscriptions_db is not db
        ):
            raise ListeningConflict("local_listening_authority_required")
        from .runtime_policy.types import PolicyDeniedError

        try:
            app.service_policy_enforcer.require_allowed(
                action_id="watchlists.items.detail.local", runtime_state_override=state
            )
        except PolicyDeniedError:
            raise ListeningConflict("local_listening_authority_required") from None
        return ListeningAuthority(profile, "local", generation)

    async def freeze():
        from .Subscriptions.article_listening_audio import freeze_listening_voice

        default = get_cli_setting("app_tts", "default_profile_id", None)
        default = str(default).strip() if default else None
        profiles = await app._ensure_tts_profile_service() if default else None
        return await freeze_listening_voice(
            tts_service=app.tts_service,
            default_profile_id=default,
            profile_service=profiles,
        )

    async def acquire(ticket, run, current):
        from tldw_chatbook.UI.audio_output_admission import acquire_audio_output

        return await acquire_audio_output(
            app, ticket, "Watchlists", run, current=current
        )

    async def speech(voice):
        bound = any(dep.kind == "profile" for dep in voice.dependencies)
        profiles = await app._ensure_tts_profile_service() if bound else None
        return app.tts_service, profiles

    from .UI.Watchlists_Modules.listening_palette import ArticleListeningCommandProvider

    # On this app only: naming it in ``TldwCli.COMMANDS`` would load it at start-up.
    app.COMMANDS = app.COMMANDS | {ArticleListeningCommandProvider}
    app.article_listening_service = ArticleListeningService(
        lambda: ArticleListeningStore(db, current_authority=authorize),
        root,
        freeze_voice=freeze,
        authorize=authorize,
        output=lambda: app.audio_output,
        acquire_output=acquire,
        speech_services=speech,
    )
    return app.article_listening_service
