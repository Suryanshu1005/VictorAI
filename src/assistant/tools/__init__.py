from __future__ import annotations

from assistant.config import Settings
from assistant.registry import ToolRegistry
from assistant.tools.audio import get_audio_tools
from assistant.tools.desktop import get_desktop_tools
from assistant.tools.notes import get_notes_tools
from assistant.tools.processes import get_process_tools
from assistant.tools.screen import VisionFn, get_screen_tools
from assistant.tools.storage import get_storage_tools
from assistant.tools.system import get_system_tools

# Compact OS-tool subset passed to small local models (3B-4B) for high tool-calling accuracy.
LOCAL_LLM_TOOLS: frozenset[str] = frozenset(
    {
        "get_system_status",
        "open_app",
        "open_folder",
        "list_installed_apps",
        "open_url",
        "search_web",
        "play_youtube",
        "lock_workstation",
        "get_volume",
        "set_volume",
        "toggle_mute",
        "take_note",
        "list_notes",
        "list_directory",
        "create_sticky_note",
        "get_clipboard",
        "set_clipboard",
        "list_open_windows",
        "control_window",
        "media_control",
    }
)


def build_default_registry(
    settings: Settings,
    *,
    vision_fn: VisionFn | None = None,
) -> ToolRegistry:
    """Create and populate the default tool registry."""
    registry = ToolRegistry()
    for spec in (
        *get_system_tools(),
        *get_audio_tools(),
        *get_desktop_tools(),
        *get_process_tools(),
        *get_storage_tools(),
        *get_screen_tools(vision_fn),
        *get_notes_tools(settings.notes_file),
    ):
        registry.register(spec)
    return registry
