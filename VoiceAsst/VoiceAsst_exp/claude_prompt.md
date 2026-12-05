I am an intermediate Python developer building a local, production-ready Windows Voice Assistant with Tool-Calling capabilities using Ollama with local AI models `gemma4:e2b` and `qwen3:4b-instruct`. 

I have attached two reference files:
1. `voice_asst.py`: Captures microphone audio (`sounddevice` + `scipy`), transcribes it via openai, gets a response, and speaks it aloud (`pyttsx3`).
2. `tool_demo.py`: A zero-SDK, pure-Python LLM tool-calling implementation using `urllib.request` to hit `http://localhost:11434/api/chat`, handling multi-turn tool execution loops, `CURRENT_DIR` state, and Human-in-the-Loop (HITL) safety checks.

Please carefully read both files and combine them into a clean, modular, production-ready and upgradable with more functions. Apply following these exact requirements:

### 1. Zero LLM SDKs (Pure Python HTTP)
- **Do NOT use** the `openai`, `ollama`, `requests`, or `langchain` packages anywhere in the codebase.
- Use Python's built-in packages as much as possible like `urllib.request` (as shown in `tool_demo.py`).
  - **Speech-to-Text:** Send the in-memory WAV audio buffer via a pure-Python `multipart/form-data` HTTP POST request to `http://localhost:11434/v1/audio/transcriptions` using `model="gemma4:e2b"`.
  - **Chat & Tool Calling:** Send JSON payloads to `http://localhost:11434/api/chat` using `model="gemma4:e2b" or "qwen3:4b-instruct"`.
- Keep only the essential audio hardware/TTS dependencies (`sounddevice`, `scipy`, `pyttsx3`).

### 2. Modular File Architecture
Organize the project into separate, maintainable files so I can easily add more tools later:
- `tools_schema.json`: Extract the entire `TOOLS_SCHEMA` array into this standalone JSON file.
- `tools.py`: Move all tool functions (`create_folder`, `write_text_file`, `copy_file`, `move_file`, `run_python_script`, `run_windows_command`), `_resolve_path`, `CURRENT_DIR` tracking, and `TOOLS_MAP` into this module. Design it cleanly so adding a new tool only requires adding a function to `tools.py` and its schema to `tools_schema.json`.
- Provide provision for loading the images, audio to model="gemma4:e2b"
- `voice_agent.py` (Main entry point): Load `tools_schema.json` dynamically on startup, manage the voice recording -> transcription -> multi-turn tool execution loop -> TTS response cycle, and maintain persistent conversation history (`messages`).

### 3. Production-Ready Enhancements & Voice UX
- **Voice-Friendly System Prompt:** Instruct `gemma4:e2b` to keep spoken replies concise, clear, and free of raw markdown symbols (`**`, `` ` ``, `#`) or huge terminal dumps so `pyttsx3` reads them naturally.
- **Voice Safety Confirmation (HITL):** For `run_python_script` (and destructive commands), allow confirming via terminal `(y/n)` or spoken `"yes"`/`"no"` prompt.
- **Resilience & Logging:** Add proper error handling for empty/silent audio transcriptions, Ollama connection failures, JSON decode errors from tool arguments, and a clean text-fallback mode (e.g., typing instead of speaking if needed).
- **Code Style:** Use clear type hints, docstrings, comments and well-commented helper functions tailored for an intermediate Python developer.

First, briefly confirm the project folder structure, then provide the complete, copy-pasteable code for `tools_schema.json`, `tools.py`, and `voice_agent.py`.
