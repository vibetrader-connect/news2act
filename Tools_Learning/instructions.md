Here are your files: `app.py`, `toolling.py`

* **`app.py`**: The Streamlit browser chat interface that tracks your active `C:/` workspace folder, runs `uv init` / `uv add` / `uv sync`, and handles text file creation, copying, and moving with expandable tool-call logs.
* **`toolling.py`**: The standalone terminal chat agent featuring real-time `[Tool Triggered]` logs, folder and file operations, arbitrary `uv` terminal execution, and a `[SAFETY CHECK]` prompt before running any Python scripts.

### Quick Start

1. Place both files in your project folder and run `uv add ollama streamlit`.
2. Make sure Ollama is running with `ollama pull qwen3:4b-instruct`.
3. Launch the Streamlit UI with `uv run streamlit run app.py` or the CLI agent with `uv run python toolling.py`.
