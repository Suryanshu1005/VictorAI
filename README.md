# System Assistant (Phase 1)

A safe, modular Windows AI system assistant built with Python 3.12, `uv`, and the Gemini Interactions API (`google-genai`).

In Phase 1, you type natural-language commands in the terminal and the assistant calls allowlisted local Windows tools with confirmation gating for sensitive actions. The core `AssistantEngine.handle_turn()` loop is UI- and voice-agnostic so Phase 2 (push-to-talk speech-to-text + text-to-speech) plugs straight in.

## Quick Start

1. Install dependencies:
   ```powershell
   uv sync
   ```
2. Create your `.env` file:
   ```powershell
   Copy-Item .env.example .env
   ```
   Open `.env` and set `GEMINI_API_KEY` to your Gemini API key.
3. Run the assistant:
   ```powershell
   uv run assistant
   ```

## Built-in Slash Commands
- `/help` — show help and example prompts
- `/tools` — list registered tools and their risk level (`safe` vs `confirm`)
- `/history [n]` — show the last `n` logged prompts, tools used, and replies (default `5`)
- `/reset` — clear conversation memory
- `/exit` — quit

## Latency & Routing
The assistant uses a 3-tier hybrid router plus streaming:
1. **`local` fast path (`<20 ms`, 0 tokens):** greetings, volume/mute, open allowlisted app, PC status, and lock PC (still confirmation-gated).
2. **`fast` LLM route (`FAST_MODEL=gemini-3.5-flash-lite`, `THINKING_LEVEL=minimal`):** everyday natural-language commands with streaming.
3. **`deep` LLM route (`GEMINI_MODEL=gemini-3.6-flash`, `DEEP_THINKING_LEVEL=low`):** storage cleanup, disk analysis, and complex multi-step questions.

All prompts, tool calls, tool results, replies, routes, `ttft_ms`, `duration_ms`, errors, and resets are logged to `data/conversations.jsonl` (configurable via `LOG_FILE` in `.env`).

## Phase 1 & 1.5 Tools
- `get_system_status` (`safe`) — CPU, RAM, disk, and battery info
- `get_cleanup_candidates` (`safe`) — measures real MB/GB in Recycle Bin, Temp, dev/browser caches, Windows Update cache, and Downloads
- `analyze_disk_usage` (`safe`) — ranks largest folders/files inside any directory (time-bounded, drill-down friendly)
- `find_large_files` (`safe`) — finds the biggest individual files with size and age
- `preview_cleanup` (`safe`) — dry-run preview of space freed by clearing an allowlisted cache
- `clean_cache` (`confirm`) — clears an allowlisted safe cache (skips locked files) after `y/N` confirmation
- `move_to_recycle_bin` (`confirm`) — reversibly moves specific user-approved files/folders to the Recycle Bin
- `open_app` (`safe`) — allowlisted apps (`notepad`, `calculator`, `explorer`, `chrome`, `edge`, `vscode`, `terminal`, `settings`, `task_manager`)
- `open_url` (`safe`) — opens `http://` or `https://` URLs in your default browser
- `get_volume`, `set_volume`, `toggle_mute` (`safe`) — Windows master audio via `pycaw`
- `take_note`, `list_notes` (`safe`) — timestamped notes saved to `data/notes.md`
- `list_directory` (`safe`) — read-only directory listing with file sizes and modified dates (max 50 entries)
- `lock_workstation` (`confirm`) — locks Windows screen after `y/N` confirmation

## Running Offline Unit Tests
```powershell
uv run pytest -v
```
