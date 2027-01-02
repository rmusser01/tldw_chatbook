# splash_screen.py
# Customizable splash screen widget for tldw_chatbook startup
# Supports static and animated splash screens with Call of Duty-style "calling cards"

import random
import re
import tomllib
import time
from typing import Optional, Dict, Any, Tuple

from textual.app import ComposeResult
from textual.containers import Container
from textual.reactive import reactive
from textual.widgets import Static, ProgressBar, Label
from textual.timer import Timer
from textual import events
from textual.message import Message

from loguru import logger

from ..Constants import DEFAULT_SPLASH_DURATION_SECONDS
from ..config import get_cli_config_path, get_cli_setting

# Import the registration system and load all effects
from ..UI.Navigation.base_app_screen import repaint_static
from ..UI.Splash_Screens import load_all_effects, get_effect_class
from ..UI.Splash_Screens.card_definitions import get_all_card_definitions
from tldw_chatbook.Widgets.pausable_progress import PausableProgressBar


# ---------------------------------------------------------------------------
# TASK-34100.13 (E7, entry-exit-handoff-17): whether, and how, the startup
# splash plays. A profile's first launch showed 10-16 s of a random card -- the
# JULES intro, a high-score table with URMOM on it -- with no skip hint before
# the setup wizard could appear. Now a first launch plays no splash, joke and
# persona cards never play at random, and TLDW_REDUCE_MOTION / NO_MOTION reduce
# motion from the first frame. Kept in this boot-resident module so the policy
# adds nothing to the ui-ready census (ADR-097).
# ---------------------------------------------------------------------------

#: Cards with jokes or invented people in them. They stay selectable by name
#: in Settings ▸ Splash Screen, but never play at random (PRODUCT.md:
#: "professional, calm").
OPT_IN_ONLY_CARDS = frozenset(
    {
        "retro_gaming_intro",  # "A JULES PRODUCTION / PRESENTING"
        "character_select",  # a JULES player card
        "arcade_high_score",  # a high-score table with URMOM on it
        "old_film",  # "TLDW PRESENTS... Starring YOU!"
    }
)

#: The ``[splash_screen]`` keys the app reads, with the defaults it uses.
SPLASH_SETTING_DEFAULTS = (
    ("enabled", True),
    ("duration", DEFAULT_SPLASH_DURATION_SECONDS),
    ("skip_on_keypress", True),
    ("show_progress", True),
    ("card_selection", "random"),
)

def random_pool(active_cards: Any, known_cards: Any) -> list:
    """The cards a random pick may choose from (never an opt-in-only card)."""
    cards = active_cards if isinstance(active_cards, (list, tuple)) else ["default"]
    pool = [
        card for card in cards if card in known_cards and card not in OPT_IN_ONLY_CARDS
    ]
    return pool or ["default"]


def splash_options(
    config: Any, environ: Any = None, *, first_launch: bool = False
) -> Optional[Dict[str, Any]]:
    """``SplashScreen`` keyword arguments, or None when no splash should play.

    Args:
        config: A mapping with ``splash_screen`` and ``appearance`` sections
            (the app passes what it read).
        environ: The process environment (defaults to ``os.environ``).
        first_launch: Whether this launch created the profile's config file
            (``config.first_profile_created_this_session()``). Review F1: a
            missing ``[first_run]`` flag is not a first launch -- a
            hand-written or pre-wizard profile never records one, and lost
            its configured splash on every launch.

    Returns:
        None on a first launch or when ``[splash_screen] enabled`` is false;
        otherwise the card, duration, skip, progress and motion settings.
    """
    from ..Utils.startup_logging import with_motion_environment
    from ..config import coerce_bool_setting

    splash = config.get("splash_screen") if hasattr(config, "get") else None
    splash = splash if hasattr(splash, "get") else {}
    if first_launch or not coerce_bool_setting(splash.get("enabled", True), True):
        return None
    appearance = config.get("appearance") if hasattr(config, "get") else None
    appearance = with_motion_environment(appearance or {}, environ)
    card = str(splash.get("card_selection", "random") or "random")
    return {
        "card_name": None if card in {"random", "sequential"} else card,
        "duration": splash.get("duration", DEFAULT_SPLASH_DURATION_SECONDS),
        "skip_on_keypress": coerce_bool_setting(
            splash.get("skip_on_keypress", True), True
        ),
        "show_progress": coerce_bool_setting(splash.get("show_progress", True), True),
        "reduced_motion": coerce_bool_setting(
            appearance.get("reduce_motion", False), False
        ),
    }


class SplashScreen(Container):
    """Customizable splash screen widget with animation support."""

    # Set the default classes to ensure proper styling
    DEFAULT_CLASSES = "splash-screen"

    # Reactive attributes
    progress: reactive[float] = reactive(0.0)
    progress_text: reactive[str] = reactive("Initializing...")
    is_active: reactive[bool] = reactive(True)
    current_frame: reactive[int] = reactive(0)

    # Default splash screen content if nothing is configured
    DEFAULT_SPLASH = """
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║  ████████╗██╗     ██████╗ ██╗    ██╗                             ║
║  ╚══██╔══╝██║     ██╔══██╗██║    ██║                             ║
║     ██║   ██║     ██║  ██║██║ █╗ ██║                             ║
║     ██║   ██║     ██║  ██║██║███╗██║                             ║
║     ██║   ███████╗██████╔╝╚███╔███╔╝                             ║
║     ╚═╝   ╚══════╝╚═════╝  ╚══╝╚══╝                              ║
║                                                                  ║
║           too long; didn't watch                                 ║
║                  chatbook                                        ║
╚══════════════════════════════════════════════════════════════════╝
"""

    def __init__(
        self,
        *,
        card_name: Optional[str] = None,
        duration: float = DEFAULT_SPLASH_DURATION_SECONDS,
        skip_on_keypress: bool = True,
        show_progress: bool = True,
        reduced_motion: bool = False,
        **kwargs,
    ) -> None:
        """Initialize the splash screen.

        Args:
            card_name: Name of the splash card to use (None for random)
            duration: How long to display the splash screen
            skip_on_keypress: Whether to allow skipping with a keypress
            show_progress: Whether to show progress bar
            reduced_motion: TASK-2154.10 (AC-04): render the chosen card's
                static content instead of playing its animation effect.
        """
        # Ensure we have proper classes set
        if "classes" not in kwargs:
            kwargs["classes"] = self.DEFAULT_CLASSES
        super().__init__(**kwargs)

        # Load configuration
        self.config = self._load_splash_config()

        # Override with parameters if provided
        self.duration = duration
        self.skip_on_keypress = skip_on_keypress
        self.show_progress = show_progress
        self.reduced_motion = bool(reduced_motion)

        # TASK-21591. Textual routes a key event to `App.focused or
        # App.screen` and bubbles it UPWARD from there, so a Container that
        # is never focused never sees one -- `on_key` below could not fire
        # and the shipped, default-true `[splash_screen] skip_on_keypress`
        # was inert. Focus is what makes the skip reachable, so it is taken
        # only when the skip is wanted: with `skip_on_keypress = false` this
        # widget stays unfocusable, which also keeps the Settings splash
        # PREVIEW (which passes False) from stealing focus from the settings
        # controls around it.
        self.can_focus = bool(skip_on_keypress)

        # Animation state
        self.start_time = time.time()
        self.animation_timer: Optional[Timer] = None
        self.fade_timer: Optional[Timer] = None
        self.auto_close_timer: Optional[Timer] = None
        self.effect_handler: Optional[Any] = None
        self._animation_interval: float = 0.05
        self._last_frame_content: Any = None

        # Select splash card
        self._cards = self._get_predefined_cards()
        selection = card_name or self.config.get("card_selection", "random")
        names = self.config.get("active_cards", ()) if selection in {"random", "sequential"} else [selection]
        if isinstance(names, (list, tuple)):
            for name in dict.fromkeys(item for item in names if isinstance(item, str)):
                if name not in self._cards:
                    custom = self._read_profile_card(name)
                    if custom is not None:
                        self._cards[name] = custom
        self.card_name = card_name or self._select_card()
        self.card_data = self._load_card(self.card_name)

        # Skip state
        self._skip_requested = False

        # SplashScreen initialized

    def _load_splash_config(self) -> Dict[str, Any]:
        """Load splash screen configuration from settings."""
        default_config = {
            "enabled": True,
            "duration": DEFAULT_SPLASH_DURATION_SECONDS,
            "skip_on_keypress": True,
            "card_selection": "random",
            "show_progress": True,
            "fade_in_duration": 0.3,
            "fade_out_duration": 0.2,
            "animation_speed": 1.0,
            "active_cards": [
                "default",
                "matrix",
                "glitch",
                "retro",  # Original
                "tech_pulse",
                "code_scroll",
                "minimal_fade",
                "blueprint",
                "arcade_high_score",  # Batch 1
                "digital_rain",
                "loading_bar",
                "starfield",
                "terminal_boot",
                "glitch_reveal",  # Batch 2
                "ascii_morph",
                "game_of_life",
                "scrolling_credits",
                "spotlight_reveal",
                "sound_bars",  # Batch 3
                "raindrops_pond",
                "pixel_zoom",
                "text_explosion",
                "old_film",
                "maze_generator",  # Batch 4 ("Crazy")
                "dwarf_fortress",  # Batch 5 ("Fantasy")
                "waveforms",
                "neural_net",
                "quantum",
                "ascii_wave",
                "binary_matrix",  # Batch 6 (Tech)
                "constellation",
                "news_ticker",
                "dna_sequence",
                "circuit_trace",
                "plasma_field",  # Batch 7
                "ascii_fire",
                "rubiks_cube",
                "data_stream",
                "fractal_zoom",
                "spinner",  # Batch 8
                "hacker_terminal",
                "cyberpunk_glitch",
                "ascii_mandala",
                "holographic",
                "quantum_tunnel",  # Batch 9
                "chaotic_typewriter",
                "spy_vs_spy",
                "phonebooths",
                "emoji_face",
                "custom_logo",  # Batch 10
                "aquarium",
                "bookshelf",
                "train_journey",
                "clock_mechanism",
                "weather",  # Batch 11
                "music_visualizer",
                "origami",
                "ant_colony",
                "neon_sign",
                "zen_garden",  # Batch 12
                "doom_fire",
                "pacman",
                "space_invaders",
                "tetris",
                "character_select",  # Gaming 1
                "achievement_unlocked",
                "versus_screen",
                "world_map",
                "level_up",
                "retro_gaming_intro",  # Gaming 2
                "psychedelic_mandala",
                "lava_lamp",
                "kaleidoscope",
                "deep_dream",  # Psychedelic 1
                "trippy_tunnel",
                "melting_screen",
                "shroom_vision",
                "hypno_swirl",
                "electric_sheep",  # Psychedelic 2
            ],
        }

        # Try to load from config
        try:
            _EFFECTS_KEYS = {"fade_in_duration", "fade_out_duration", "animation_speed"}
            # One read per key (TASK-34100.43). get_cli_setting has no
            # whole-section form: TASK-32804.8's get_cli_setting(
            # "splash_screen", default={}) returned that default, so this
            # widget kept every built-in value -- the 79-card random pool, and
            # no profile card listed in active_cards ever loaded. Warm reads
            # are lock-free (TASK-32804.1, PERF-06).
            config = {
                key: get_cli_setting(
                    "splash_screen.effects" if key in _EFFECTS_KEYS else "splash_screen",
                    key,
                    value,
                )
                for key, value in default_config.items()
            }
            # Review r2: a hand-edited table can hold any type, and an
            # unhashable selection or card stopped the app launching.
            if not isinstance(config["card_selection"], str):
                config["card_selection"] = default_config["card_selection"]
            cards = config["active_cards"]
            config["active_cards"] = (
                [card for card in cards if isinstance(card, str)]
                if isinstance(cards, (list, tuple))
                else default_config["active_cards"]
            )

            return config
        except Exception as e:
            logger.error(f"Failed to load splash screen config: {e}")
            return default_config

    _sequential_card_index: int = 0

    def _select_card(self) -> str:
        """Select which splash card to use based on config."""
        card_selection = self.config.get("card_selection", "random")

        if card_selection == "sequential":
            selectable_cards = random_pool(
                self.config.get("active_cards", ["default"]),
                self._cards,
            )
            index = type(self)._sequential_card_index % len(selectable_cards)
            type(self)._sequential_card_index = (index + 1) % len(selectable_cards)
            selected_card = selectable_cards[index]
            logger.info(f"Sequentially selected splash card: {selected_card}")
            return selected_card
        elif card_selection == "random":
            # Pick random from active cards that have registered definitions.
            # TASK-34100.13: joke and persona cards (the JULES intro, the
            # URMOM high-score table) only play when chosen by name.
            selectable_cards = random_pool(
                self.config.get("active_cards", ["default"]),
                self._cards,
            )
            selected_card = random.choice(selectable_cards)
            logger.info(f"Randomly selected splash card: {selected_card}")
            return selected_card
        else:
            # Specific card name was set
            logger.info(f"Using specifically configured splash card: {card_selection}")
            return card_selection

    def _load_card(self, card_name: str) -> Dict[str, Any]:
        """Load card data from configuration."""
        cards = self._cards
        if card_name in cards:
            return cards[card_name]
        else:
            logger.warning(f"Splash card '{card_name}' not found, using default")
            return cards.get(
                "default",
                {
                    "type": "static",
                    "content": self.DEFAULT_SPLASH,
                    "style": "bold white on black",
                },
            )

    @staticmethod
    def _read_profile_card(name: str) -> dict[str, Any] | None:
        """Read one named TOML card beside the active profile configuration."""
        if re.fullmatch(r"[A-Za-z0-9_-]{1,128}", name) is None:
            return None
        path = get_cli_config_path().parent / "splash_cards" / f"{name}.toml"
        try:
            if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
                return None
            with path.open("rb") as source:
                raw = source.read(256 * 1024 + 1)
            if len(raw) > 256 * 1024:
                return None
            document = tomllib.loads(raw.decode("utf-8"))
        except (OSError, ValueError, RecursionError):
            return None
        card = document.get("card", document)
        if isinstance(card, dict) and card.get("type") in ("static", "animated"):
            return card
        return None

    def _get_predefined_cards(self) -> Dict[str, Dict[str, Any]]:
        """Get all predefined splash cards."""
        cards = get_all_card_definitions()

        # Handle custom image special case
        if "custom_image" in cards:
            custom_image_path = get_cli_setting(
                "splash_screen.effects", "custom_image_path", ""
            ) or get_cli_setting("splash_screen", "custom_image_path", "")
            if custom_image_path:
                cards["custom_image"]["image_path"] = custom_image_path

        return cards

    def compose(self) -> ComposeResult:
        """Compose the splash screen layout."""
        # Directly yield the display widget without containers
        yield Static("", id="splash-display", classes="splash-display")

        # Progress bar (if enabled)
        if self.show_progress:
            yield PausableProgressBar(
                total=1.0,  # `progress` is a 0.0-1.0 fraction
                show_eta=False,
                show_percentage=True,
                id="splash-progress",
                classes="splash-progress",
            )
            yield Label(
                self.progress_text,
                id="splash-progress-text",
                classes="splash-progress-text",
            )

        # TASK-34100.13 (new-coverage-power-01): any key skips the splash,
        # and now it says so -- the skip worked but nobody could tell.
        if self.skip_on_keypress:
            yield Static(
                "Press any key to skip",
                id="splash-skip-hint",
                classes="splash-skip-hint",
            )

    async def on_mount(self) -> None:
        """Handle mount event."""
        logger.info(
            f"Splash screen mounted - duration: {self.duration}s, card: {self.card_name}"
        )
        # Start the splash screen
        await self._start_splash()

        # TASK-21591: take focus so key events are routed here rather than to
        # the screen. Only when the skip is enabled -- see `__init__`.
        if self.skip_on_keypress:
            self.focus()

        # Schedule auto-close
        if self.duration > 0:
            self.auto_close_timer = self.set_timer(self.duration, self._request_close)
            logger.info(f"Splash screen auto-close timer set for {self.duration}s")

    async def _start_splash(self) -> None:
        """Start the splash screen display."""
        # Check card type
        card_type = self.card_data.get("type", "static")
        logger.info(
            f"Starting splash screen - type: {card_type}, card: {self.card_name}"
        )

        if card_type == "static":
            # Display static content
            content = self.card_data.get("content", self.DEFAULT_SPLASH)
            style = self.card_data.get("style", "bold white on black")
            logger.info(
                f"Setting static content: {len(content)} chars with style: {style}"
            )

            display = self.query_one("#splash-display", Static)
            # Try updating with plain string instead of Text object
            display.update(content)

        elif card_type == "animated":
            if self.reduced_motion:
                # TASK-2154.10 (AC-04): render the SAME card's static content
                # instead of playing its effect -- branding and readability
                # survive, motion does not.
                logger.info(f"Reduced motion: rendering '{self.card_name}' statically")
                self._display_static_fallback()
                return
            # Start animation
            self._start_animation()

    def _start_animation(self) -> None:
        """Start animation based on card type and effect."""
        effect_type = self.card_data.get("effect")
        logger.debug(f"Starting animation with effect: {effect_type}")

        if effect_type:
            load_all_effects()
            # Get the effect class from the registry
            effect_class = get_effect_class(effect_type)

            if effect_class:
                # Get terminal size
                width, height = self._get_terminal_size()
                logger.debug(f"Terminal size: {width}x{height}")

                # Create effect handler with card data as kwargs
                effect_kwargs = dict(self.card_data)
                card_reveal_duration = effect_kwargs.get("duration")
                if (
                    card_reveal_duration is not None
                    and self.duration > 0
                    and card_reveal_duration > self.duration
                ):
                    # A reveal longer than the splash's own lifetime would be
                    # cut off mid-reveal when the auto-close timer fires, which
                    # reads as the intro skipping from an early frame straight
                    # to its end. Compress the reveal to fit the lifetime.
                    effect_kwargs["duration"] = self.duration
                try:
                    self.effect_handler = effect_class(
                        self, width=width, height=height, **effect_kwargs
                    )
                    try:
                        speed_multiplier = float(self.config.get("animation_speed", 1.0))
                    except (TypeError, ValueError):
                        speed_multiplier = 1.0
                    if speed_multiplier <= 0:
                        speed_multiplier = 1.0
                    base_interval = float(self.card_data.get("animation_speed", 0.05))
                    self._animation_interval = max(
                        base_interval / speed_multiplier, 0.01
                    )
                    self._last_frame_content = None
                    # Render frame 0 synchronously: playback must be visible
                    # the moment the splash mounts, and a contended event loop
                    # must not let the auto-close timer beat every frame.
                    self._render_animation_frame()

                    # Start animation timer
                    self.animation_timer = self.set_interval(
                        self._animation_interval,
                        self._update_animation,
                    )
                    logger.debug(f"Animation started successfully for {effect_type}")
                except Exception as e:
                    logger.error(f"Failed to create effect {effect_type}: {e}")
                    self.effect_handler = None
                    self._display_static_fallback()
            else:
                logger.warning(f"Unknown effect type: {effect_type}")
                # Fall back to static display
                self._display_static_fallback()
        else:
            # No effect specified
            self._display_static_fallback()

    def _display_static_fallback(self) -> None:
        """Display static content as fallback."""
        content = self.card_data.get("content", self.DEFAULT_SPLASH)
        self.card_data.get("style", "bold white on black")
        logger.info(f"Displaying static fallback with {len(content)} chars")

        display = self.query_one("#splash-display", Static)
        # Use plain string for fallback too
        display.update(content)

    def _get_terminal_size(self) -> Tuple[int, int]:
        """Get the current terminal size."""
        try:
            # Try to get from display widget
            display = self.query_one("#splash-display", Static)
            width, height = display.size.width, display.size.height
            # Ensure we have valid dimensions
            if width > 0 and height > 0:
                return width, height
        except Exception:
            pass

        # Try to get app size
        if hasattr(self, "app") and self.app:
            width = self.app.size.width
            # Effects ask before the first layout: leave out the rows the
            # stylesheet gives the bar, its text (and margin) and the hint.
            height = self.app.size.height
            height -= 3 * self.show_progress + self.skip_on_keypress
            if width > 0 and height > 0:
                return width, height

        # Fallback to defaults
        return 80, 24

    def _update_animation(self) -> None:
        """Update animation frame.

        TASK-21595: the repaint passes ``layout=False``. ``Static.update``
        defaults to ``layout=True``, so every animation frame used to arm a
        full ``Screen._refresh_layout`` / ``Compositor.reflow``; at the
        ``animation_speed`` values the shipped cards use (0.01-0.1 s, i.e.
        10-100 fps) that is 10-100 whole-screen layout passes per second
        during startup, the one moment the app is already contended.

        Skipping layout is sound because ``#splash-display`` cannot be sized
        by its content: both stylesheets that select it size it from its
        container (``height: 1fr`` in ``css/features/_splash.tcss``, 100% in
        ``css/components/_settings_splash_theme.tcss``). ``Tests/UI/test_timer_path_layout_cost.py``
        pins that as a geometry-equivalence A/B rather than by inspection.
        """
        # Skip while the screen/tab is inactive so hidden tabs burn no CPU.
        if not self.is_attached or not self.screen.is_active:
            return
        if self.effect_handler:
            try:
                self._render_animation_frame()
            except Exception as e:
                logger.error(f"Error updating animation frame: {e}")
                # Stop animation and show static fallback
                if self.animation_timer:
                    self.animation_timer.stop()
                self._display_static_fallback()

    def _render_animation_frame(self) -> None:
        """Render one animation frame into the display widget.

        Playback is frame-locked: the effect's clock is re-anchored so one
        *rendered* frame advances it by exactly one animation interval.
        Textual's interval timer permanently skips callbacks that could not
        run while the event loop was blocked, and the effects derive their
        progression from ``time.time() - effect.start_time`` -- so without
        this re-anchor, startup contention (imports, first paint, terminal
        writes) lets wall-clock time race ahead of rendered frames and
        reveals jump forward, in the worst case from the first frame
        straight to the final one. With it, contention merely slows the
        animation down.
        """
        if self.effect_handler is None:
            return
        # current_frame counts already-rendered frames, so the frame about
        # to be rendered sits (current_frame + 1) intervals into the effect.
        # Delta-clocked effects (FRAME_DELTA_CLOCK) instead read start_time
        # as their previous-frame timestamp and reset it inside update(), so
        # they get a constant one-interval delta per rendered frame -- an
        # increasingly old anchor would compound their per-frame deltas and
        # accelerate them (Qodo review of PR #2329).
        if getattr(self.effect_handler, "FRAME_DELTA_CLOCK", False):
            self.effect_handler.start_time = time.time() - self._animation_interval
        else:
            self.effect_handler.start_time = (
                time.time() - (self.current_frame + 1) * self._animation_interval
            )
        frame_content = self.effect_handler.update()
        if not frame_content:
            return
        if frame_content != self._last_frame_content:
            # Update display. layout=False: splash frames repaint the same
            # fixed-size display region, and a layout pass per frame was
            # 10-100 whole-screen reflows per second during startup
            # (TASK-21595's regression test pins this).
            display = self.query_one("#splash-display", Static)
            repaint_static(display, frame_content)
            self._last_frame_content = frame_content
        self.current_frame += 1

    def update_progress(self, value: float, text: str = "") -> None:
        """Update progress bar and text.

        Args:
            value: Progress as a fraction (0.0-1.0), the unit cards read
                from ``progress``
            text: Progress text to display
        """
        self.progress = value
        if text:
            self.progress_text = text

        # Update progress bar if it exists
        try:
            progress_bar = self.query_one("#splash-progress", ProgressBar)
            progress_bar.update(progress=value)

            if text:
                progress_text = self.query_one("#splash-progress-text", Label)
                progress_text.update(text)
        except Exception:
            pass

    async def on_key(self, event: events.Key) -> None:
        """Dismiss the splash on any key, when the skip is enabled.

        TASK-21591. The key is CONSUMED: the splash is a modal overlay over
        an app that is not interactive yet, and while it is up the key's
        whole job is to dismiss it. Letting the event bubble instead was
        tried and rejected -- it preserved ``ctrl+q``/``ctrl+p`` during the
        splash, but it also let a shell-destination key through, and because
        ``action_shell_destination`` *posts* its ``NavigateToScreen`` the
        request was then handled AFTER the now-immediate splash close had
        pushed the initial screen, so F9 mid-splash landed the user on
        Settings. That is the exact behaviour task-1339 locked (see
        ``test_navigation_keypress_during_splash_is_safely_ignored``).
        Stopping the event keeps every already-decided contract intact.
        ``ctrl+q`` never reaches this handler: TASK-33622.10 made the app's
        Ctrl+Q a priority binding, which Textual runs before dispatching the
        key to the focused splash, so it quits rather than dismissing.
        """
        if self.skip_on_keypress and not self._skip_requested:
            event.stop()
            event.prevent_default()
            self.request_skip()

    def request_skip(self) -> None:
        """Skip the splash in response to a user action, if allowed.

        Public seam for skip triggers that are not the focused splash's own
        key handling (``on_key`` above routes here too; idempotent via
        ``_request_close``).
        """
        if self.skip_on_keypress:
            self._request_close()

    def _request_close(self) -> None:
        """Request the splash screen to close."""
        if self._skip_requested:
            return

        self._skip_requested = True
        logger.info("Splash screen close requested")

        # Cancel timers
        if self.animation_timer:
            self.animation_timer.stop()
        if self.auto_close_timer:
            self.auto_close_timer.stop()

        # Start fade out
        self._start_fade_out()

    def _start_fade_out(self) -> None:
        """Start fade out animation."""
        # For now, just close immediately
        # TODO: Implement actual fade animation
        self.close()

    def close(self) -> None:
        """Close the splash screen."""
        self.is_active = False
        logger.info("Splash screen closing")

        # Stop any running timers
        if self.animation_timer:
            self.animation_timer.stop()
        if self.fade_timer:
            self.fade_timer.stop()
        if self.auto_close_timer:
            self.auto_close_timer.stop()

        # Post close event
        self.post_message(self.Closed())
        logger.info("Splash screen Closed message posted")

    class Closed(Message):
        """Message sent when splash screen closes."""

        pass


# For backward compatibility
class SplashScreenClosed(events.Event):
    """Event fired when splash screen closes."""

    pass
