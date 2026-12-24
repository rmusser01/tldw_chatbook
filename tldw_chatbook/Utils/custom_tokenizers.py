"""Compatibility module alias for the canonical custom-tokenizer service."""

import sys
from typing import TYPE_CHECKING

from tldw_chatbook.Chat import custom_tokenizers as _implementation

if TYPE_CHECKING:
    from tldw_chatbook.Chat.custom_tokenizers import (
        count_messages_with_custom as count_messages_with_custom,
        count_tokens_with_custom as count_tokens_with_custom,
        custom_tokenizers_available as custom_tokenizers_available,
    )

# One module dictionary preserves the manager, native functions and live patches.
sys.modules[__name__] = _implementation
