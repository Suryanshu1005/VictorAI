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

## Providers, Latency & Routing
VictorAI uses a provider-agnostic `LLMProvider` interface (`GeminiProvider` + local `OllamaProvider`) with a 3-tier hybrid router and streaming:
1. **`local` rules (`<20 ms`, 0 tokens):** greetings, volume/mute, open allowlisted app, PC status, and lock PC (still confirmation-gated).
2. **`local_llm` via Ollama (`OLLAMA_MODEL=qwen2.5:3b`, free/offline):** everyday OS paraphrases & simple commands using a compact 10-tool subset. Falls back automatically to Gemini if Ollama is offline.
3. **`deep` via Gemini (`GEMINI_MODEL=gemini-3.6-flash`, `DEEP_THINKING_LEVEL=low`):** storage cleanup, disk analysis, and complex multi-step questions with all 16 tools.

Set `LLM_PROVIDER` in `.env` to `hybrid` (default), `ollama` (100% local, no API key needed), or `gemini` (cloud only).

All prompts, tool calls, tool results, replies, routes, `ttft_ms`, `duration_ms`, errors, and resets are logged to `data/conversations.jsonl` (configurable via `LOG_FILE` in `.env`).

## Phase 1 & 1.5 Tools
- `get_system_status` (`safe`) — CPU, RAM, disk, and battery info
- `get_cleanup_candidates` (`safe`) — measures real MB/GB in Recycle Bin, Temp, dev/browser caches, Windows Update cache, and Downloads
- `analyze_disk_usage` (`safe`) — ranks largest folders/files inside any directory (time-bounded, drill-down friendly)
- `find_large_files` (`safe`) — finds the biggest individual files with size and age
- `preview_cleanup` (`safe`) — dry-run preview of space freed by clearing an allowlisted cache
- `clean_cache` (`confirm`) — clears an allowlisted safe cache (skips locked files) after `y/N` confirmation
- `move_to_recycle_bin` (`confirm`) — reversibly moves specific user-approved files/folders to the Recycle Bin
- `list_top_processes` (`safe`) — ranks running processes by RAM or CPU (grouped by app name by default)
- `get_process_details` (`safe`) — detailed info + direct subprocesses/children for any PID or app name
- `terminate_process` (`confirm`) — stops a specific user-approved PID (blocks critical Windows processes and self)
- `create_sticky_note` (`safe`) — creates a real note in the Windows Sticky Notes desktop app
- `get_clipboard`, `set_clipboard` (`safe`) — reads/writes Windows clipboard text
- `list_open_windows`, `control_window` (`safe`) — lists, focuses, minimizes, maximizes, restores, or gracefully closes open windows
- `media_control` (`safe`) — sends global media keys (`play_pause`, `next`, `previous`, `stop`)
- `open_app` (`safe`) — allowlisted apps (`notepad`, `calculator`, `explorer`, `chrome`, `edge`, `vscode`, `terminal`, `settings`, `sticky_notes`, `task_manager`)
- `open_url` (`safe`) — opens `http://` or `https://` URLs in your default browser
- `get_volume`, `set_volume`, `toggle_mute` (`safe`) — Windows master audio via `pycaw`
- `take_note`, `list_notes` (`safe`) — timestamped notes saved to `data/notes.md`
- `list_directory` (`safe`) — read-only directory listing with file sizes and modified dates (max 50 entries)
- `lock_workstation` (`confirm`) — locks Windows screen after `y/N` confirmation

## Running Offline Unit Tests
```powershell
uv run pytest -v
```

## Phase 2: Push-to-Talk Voice Mode
Install the optional voice dependencies (keeps the base CLI install lightweight):
```powershell
uv sync --extra voice
```
List your microphones:
```powershell
uv run assistant-voice --list-mics
```
Start voice mode (**hands-free wake activation by default**, with **`Ctrl+Space`** as instant override / barge-in):
```powershell
uv run assistant-voice
```
- **Say `"Hey Victor"`** → chime → speak command, or **one-breath**: *"Hey Victor, open Chrome."*
- **Follow-up window (`8s`):** reply naturally without repeating *"Hey Victor"*; say *"Thanks"* or *"Okay"* to return to passive listening.
- **Push-to-talk only:** `uv run assistant-voice --ptt`
- **Mic selection:** pass `--mic <index>` or set `VOICE_MIC_NAME=Intel` / `LIVEY` in `.env` (resists USB index shifts).
- **Optional `openWakeWord` ONNX backend:** `uv sync --extra wake` and `uv run assistant-voice --wake-backend openwakeword` (defaults to pretrained `hey_jarvis` or custom `WAKE_MODEL_PATH=.onnx`).
- **TTS:** defaults to **local `kokoro-onnx`** (`am_michael`, weighted blends supported e.g. `am_michael:0.7,bm_george:0.3`, 0 VRAM — auto-falls back to `edge-tts` streaming → offline Windows SAPI5).
- Sensitive actions (`clean_cache`, `move_to_recycle_bin`, `lock_workstation`, `terminate_process`) ask for spoken `"yes"` / `"confirm"` and cancel safely on silence or unclear speech.
- All voice turns use the same `AssistantEngine` and log straight to `data/conversations.jsonl`.
