"""Conversation selection dialog for TTS audio generation"""

from textual.app import ComposeResult
from textual.containers import Container, Horizontal, Vertical, ScrollableContainer
from textual.widgets import Button, Label, Static, Input, RadioButton, RadioSet
from textual.screen import ModalScreen
from typing import Optional, Dict, Any, List
from .audiobook_source_pager import AudioSourcePager, SourceLoader


class ConversationItem(Container):
    """A single conversation item in the selection list"""

    def __init__(
        self,
        conversation_id: int | str,
        title: str,
        model_name: str,
        message_count: int,
        created_at: str,
        updated_at: str,
        *,
        selected: bool = False,
    ) -> None:
        super().__init__()
        self.conversation_id = conversation_id
        self.title = title
        self.model_name = model_name
        self.message_count = message_count
        self.created_at = created_at
        self.updated_at = updated_at
        self.selected = selected

    def compose(self) -> ComposeResult:
        """Build the conversation item UI"""
        with Horizontal(classes="conversation-item"):
            yield RadioButton(
                label="",
                value=self.selected,
                id=f"conv-radio-{self.conversation_id}",
                name="conversation-selection",
            )
            with Vertical(classes="conversation-details"):
                # TASK-38585: the title is user-authored. `markup=False`
                # keeps it on screen verbatim: through the markup parser a
                # "[/]" in a conversation title raises MarkupError and
                # bracketed text ("[draft]") is silently swallowed.
                yield Label(
                    self.title or "Untitled Conversation",
                    markup=False,
                    classes="conversation-title",
                )
                yield Static(
                    f"Model: {self.model_name} | Messages: {self.message_count}",
                    classes="conversation-info",
                    markup=False,
                )
                yield Static(
                    f"Created: {self.created_at} | Updated: {self.updated_at}",
                    classes="conversation-date",
                    markup=False,
                )


class ConversationSelectionDialog(ModalScreen[Optional[Dict[str, Any]]]):
    """Dialog for selecting a conversation to convert to audio"""

    BUNDLED_SCREEN_CSS = """
    ConversationSelectionDialog {
        align: center middle;
    }
    
    #conversation-selection-container {
        width: 80;
        height: 50;
        max-height: 80%;
        background: $surface;
        border: thick $primary;
        padding: 1;
    }
    
    .dialog-title {
        text-align: center;
        text-style: bold;
        margin-bottom: 1;
    }
    
    .search-row {
        height: 3;
        margin-bottom: 1;
    }
    
    #conversation-search-input {
        width: 100%;
    }
    
    #conversations-list-container {
        height: 1fr;
        border: solid $secondary;
        margin-bottom: 1;
    }
    
    .conversation-item {
        padding: 1;
        margin-bottom: 1;
        border-bottom: dashed $secondary;
    }
    
    .conversation-item:hover {
        background: $boost;
    }
    
    .conversation-details {
        width: 1fr;
        margin-left: 1;
    }
    
    .conversation-title {
        text-style: bold;
    }
    
    .conversation-info {
        color: $text-muted;
    }
    
    .conversation-date {
        color: $text-disabled;
    }
    
    .options-section {
        height: auto;
        margin-bottom: 1;
        padding: 1;
        border: solid $secondary;
    }
    
    .option-label {
        width: 20;
        margin-right: 1;
    }
    
    .button-row {
        dock: bottom;
        height: 3;
        align: center middle;
        margin-top: 1;
    }
    
    .button-row Button {
        margin: 0 1;
    }
    """

    def __init__(
        self,
        conversations: List[Dict[str, Any]],
        *,
        load_page: SourceLoader | None = None,
        has_more: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.conversations = conversations
        self.conversation_items: List[ConversationItem] = []
        self.selected_conversation_id: int | str | None = None
        self.load_page = load_page
        self.has_more = has_more

    def compose(self) -> ComposeResult:
        """Build the dialog UI"""
        with Container(id="conversation-selection-container"):
            yield Label(
                "Select Conversation for Audio Generation", classes="dialog-title"
            )

            # Search input
            with Horizontal(classes="search-row"):
                yield Input(
                    placeholder="Search conversations by title...",
                    id="conversation-search-input",
                )

            # Conversations list. Deliberately NOT wrapped in a RadioSet: the
            # per-conversation radios sit inside item layout containers, and
            # RadioSet only manages direct RadioButton children -- a nested
            # radio crashes its pressed_index bookkeeping (ValueError) and its
            # handler consumes the Changed event before this dialog sees it.
            # Mutual exclusivity is enforced in on_radio_button_changed below.
            with ScrollableContainer(id="conversations-list-container"):
                yield Vertical(id="conversations-list")

            if self.load_page:
                yield AudioSourcePager(
                    self.load_page, self.load_conversations, self.has_more
                )

            # Options section
            with Vertical(classes="options-section"):
                yield Label("Export Options:", classes="section-title")

                with Horizontal(classes="form-row"):
                    yield Label("Include:", classes="option-label")
                    with Vertical():
                        yield RadioSet(
                            RadioButton("All messages", id="include-all", value=True),
                            RadioButton("User messages only", id="include-user"),
                            RadioButton(
                                "Assistant messages only", id="include-assistant"
                            ),
                            id="include-options",
                        )

                with Horizontal(classes="form-row"):
                    yield Label("Format:", classes="option-label")
                    with Vertical():
                        yield RadioSet(
                            RadioButton(
                                "Include speaker names",
                                id="format-speakers",
                                value=True,
                            ),
                            RadioButton("Messages only", id="format-messages"),
                            id="format-options",
                        )

            # Action buttons
            with Horizontal(classes="button-row"):
                yield Button(
                    "Generate Audio",
                    id="generate-btn",
                    variant="primary",
                    disabled=True,
                )
                yield Button("Cancel", id="cancel-btn", variant="default")

    async def on_mount(self) -> None:
        await self.load_conversations(self.conversations)

    async def load_conversations(self, conversations: List[Dict[str, Any]]) -> None:
        """Load conversations into the list"""
        conversations_list = self.query_one("#conversations-list", Vertical)
        await conversations_list.remove_children()
        self.conversations = conversations
        self.conversation_items.clear()

        for conv in conversations:
            # Create conversation item
            item = ConversationItem(
                conversation_id=conv["conversation_id"],
                title=conv.get("title", ""),
                model_name=conv.get("model_name", "Unknown"),
                message_count=conv.get("message_count", 0),
                created_at=conv.get("created_at", "Unknown"),
                updated_at=conv.get("updated_at", "Unknown"),
                selected=conv["conversation_id"] == self.selected_conversation_id,
            )

            self.conversation_items.append(item)
        if self.conversation_items:
            await conversations_list.mount(*self.conversation_items)

    def on_input_changed(self, event: Input.Changed) -> None:
        """Handle search input changes"""
        if event.input.id == "conversation-search-input":
            search_term = event.value.lower()
            if self.load_page:
                self.query_one(AudioSourcePager).search(search_term)
            else:
                self.filter_conversations(search_term)

    def filter_conversations(self, search_term: str) -> None:
        """Filter conversations based on search term"""
        for item in self.conversation_items:
            if search_term:
                # Search in title
                visible = search_term in item.title.lower()
                item.display = visible
            else:
                item.display = True

    def on_radio_button_changed(self, event: RadioButton.Changed) -> None:
        """Handle conversation radio selection, enforcing mutual exclusivity."""
        if event.radio_button.name != "conversation-selection":
            return
        item = next(
            (
                node
                for node in event.radio_button.ancestors
                if isinstance(node, ConversationItem)
            ),
            None,
        )
        if item is None:
            return
        conversation_id = item.conversation_id
        if event.value:
            # One-of-N is this dialog's job (see compose): turn the previous
            # selection off without re-entering this handler.
            previous_id = self.selected_conversation_id
            if previous_id is not None and previous_id != conversation_id:
                with self.prevent(RadioButton.Changed):
                    for radio in self.query(f"#conv-radio-{previous_id}").results(
                        RadioButton
                    ):
                        radio.value = False
            self.selected_conversation_id = conversation_id
            self.query_one("#generate-btn", Button).disabled = False
        elif conversation_id == self.selected_conversation_id:
            # The selected radio was toggled back off.
            self.selected_conversation_id = None
            self.query_one("#generate-btn", Button).disabled = True

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle button presses"""
        if event.button.id == "generate-btn":
            self.generate_audio()
        elif event.button.id == "cancel-btn":
            self.dismiss(None)

    def generate_audio(self) -> None:
        """Generate audio for selected conversation"""
        if self.selected_conversation_id is None:
            self.app.notify("No conversation selected", severity="warning")
            return

        # Get selected options
        include_options = self.query_one("#include-options", RadioSet)
        include_all = include_options.pressed_button.id == "include-all"
        include_user = include_options.pressed_button.id == "include-user"
        include_assistant = include_options.pressed_button.id == "include-assistant"

        format_options = self.query_one("#format-options", RadioSet)
        include_speakers = format_options.pressed_button.id == "format-speakers"

        # Build result
        result = {
            "conversation_id": self.selected_conversation_id,
            "include_all": include_all,
            "include_user": include_user,
            "include_assistant": include_assistant,
            "include_speakers": include_speakers,
        }

        self.dismiss(result)
