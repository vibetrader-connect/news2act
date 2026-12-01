# Claude Prompt: Local LLM Tool Calling with Ollama (`qwen3:4b-instruct`)

I am a beginner trying to understand how Local LLMs use **Tool Calling (Function Calling)** to interact with my computer's file system. 

Please help me build a beginner-friendly local AI agent in Python using **Ollama** with the model **`qwen3:4b-instruct`**.

### Part 1: Conceptual Explanation (Keep it Beginner-Friendly)
Before giving me the code, please explain in simple, step-by-step detail in downloadable markdown file:
1. How an LLM actually "calls" a tool (clarifying that the LLM doesn't run the code itself, it just outputs structured JSON asking Python to run a function).
2. The back-and-forth loop between my Python script, the `qwen3:4b-instruct` model, and my local file system.

### Part 2: Create a interactive chat session with local llm via python code streamlit package:
Create a very interactive session by using python code
Have the following tool set ready 
1. If ask create a new project folder, it should create a new project in drive C:/ with the name I given
2. whenever I ask run uv init, it should run the uv init in the same folder which we created `uv init`.
3. whenever I ask uv add, uv sync... it should Install the required dependencies (such as the official `ollama` Python library) using `uv add`.

### Part 3: Complete `toolling.py` Code
Write a clean, well-commented `toolling.py` file that creates an interactive terminal chat loop with `qwen3:4b-instruct`. The assistant must be equipped with Python tools (functions) to perform the following file system actions based on my chat prompts:
1. **Create Folder:** Create a new folder/directory.
2. **Create/Write Text File:** Create a new `.txt` file (or overwrite/update an existing one) with content I specify in the chat.
3. **Copy File:** Copy a file from one location/folder to another.
4. **Move/Paste File:** Move (cut and paste) a file from one location/folder to another.
5. **Run Script (Optional/Safe):** Explain how a tool for running a Python script would look, with a safety confirmation prompt before executing.
6. **Terminal commands:** run the terminal command which I requested to do like uv init, uv add..., uv sync, 

### Code Requirements:
* Use the official `ollama` Python SDK (`ollama.chat`) and pass the Python functions directly into the `tools` parameter.
* Include clear docstrings and type hints on every tool function so `qwen3:4b-instruct` knows how and when to use them.
* Print clear logs in the terminal whenever the LLM decides to trigger a tool (e.g., `[Tool Triggered: create_file]`) so I can visually see the tool-calling process happening in real time.
* Ensure the model receives the tool's output back and gives me a final natural-language confirmation in the chat.
