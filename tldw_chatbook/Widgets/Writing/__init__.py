"""Writing Suite widgets."""

from .writing_agent_panel import WritingAgentPanel
from .writing_detail_panel import WritingDetailPanel
from .writing_leader_popup import WritingLeaderPopup
from .writing_modals import (
    WritingMetadataModal,
    WritingNameInputModal,
    WritingQuickJumpModal,
    WritingTrashModal,
    WritingVersionsModal,
)
from .writing_outline_rail import WritingOutlineRail
from .writing_outline_tree import WritingOutlineTree
from .writing_prose_editor import WritingProseEditor
from .writing_source_panel import WritingSourcePanel

__all__ = [
    "WritingAgentPanel",
    "WritingDetailPanel",
    "WritingLeaderPopup",
    "WritingMetadataModal",
    "WritingNameInputModal",
    "WritingOutlineRail",
    "WritingOutlineTree",
    "WritingProseEditor",
    "WritingQuickJumpModal",
    "WritingSourcePanel",
    "WritingTrashModal",
    "WritingVersionsModal",
]
