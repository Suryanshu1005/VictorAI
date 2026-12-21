from __future__ import annotations

from assistant.config import Settings
from assistant.registry import ToolRegistry
from assistant.tools.audio import get_audio_tools
from assistant.tools.notes import get_notes_tools
from assistant.tools.storage import get_storage_tools
from assistant.tools.system import get_system_tools

# Compact OS-tool subset passed to small local models (3B-4B) for high tool-calling accuracy.
LOCAL_LLM_TOOLS: frozenset[str] = frozenset(
    {
        "get_system_status",
        "open_app",
        "open_url",
        "lock_workstation",
        "get_volume",
        "set_volume",
        "toggle_mute",
        "take_note",
        "list_notes",
        "list_directory",
    }
)


def build_default_registry(settings: Settings) -> ToolRegistry:
    """Create and populate the default Phase 1 tool registry."""
    registry = ToolRegistry()
    for spec in (
        *get_system_tools(),
        *get_audio_tools(),
        *get_storage_tools(),
        *get_notes_tools(settings.notes_file),
    ):
        registry.register(spec)
    return registry
