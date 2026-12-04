"""
PURE PYTHON LLM TOOL-CALLING DEMO (ZERO THIRD-PARTY PACKAGES)
=============================================================
This script demonstrates how LLM Function/Tool Calling actually works under the hood
without using helper SDKs like `ollama`, `openai`, `langchain`, or `agents`.

Key Concepts Demonstrated:
1. Raw HTTP POST requests using Python's built-in `urllib.request`.
2. Manual JSON Schema definitions (what SDKs normally auto-generate from docstrings).
3. The Multi-Turn Tool Loop:
   User Prompt -> LLM requests Tool -> Python executes Tool -> Result sent back to LLM -> Final Answer.
4. Executing Windows Command Prompt (`cmd.exe`) commands from Python.
"""

import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

# Ollama's native local REST API endpoint for chat completions
OLLAMA_API_URL = "http://localhost:11434/api/chat"

# Make sure you have pulled this model locally via: `ollama pull qwen3:4b-instruct`
MODEL_NAME = "qwen3:4b-instruct"

# Global variable to track the active working directory across multiple tool calls.
# If the LLM creates and enters a folder in Step 1, Step 2 will run inside that new folder.
CURRENT_DIR = os.getcwd()


def _resolve_path(path: str) -> str:
    """Helper function: Converts a relative path (like 'notes.txt') into a full path
    anchored to CURRENT_DIR, while leaving full paths (like 'C:/temp/notes.txt') unchanged.
    """
    if os.path.isabs(path):
        return path
    return os.path.join(CURRENT_DIR, path)


# ==============================================================================
# SECTION 1: ACTUAL PYTHON FUNCTIONS (THE "TOOLS" ON YOUR MACHINE)
# ==============================================================================
# NOTE: The LLM *never* sees the Python code inside these functions.
# The LLM only sees the JSON Schema in Section 2, decides which function name
# and arguments to request, and our Python loop executes the real code below.


def create_folder(folder_path: str) -> str:
    """Creates a directory and updates CURRENT_DIR so subsequent commands run inside it."""
    global CURRENT_DIR
    target_path = _resolve_path(folder_path)
    try:
        os.makedirs(target_path, exist_ok=True)
        CURRENT_DIR = os.path.abspath(target_path)
        return f"Folder created at '{CURRENT_DIR}' and set as active directory."
    except Exception as e:
        return f"Failed to create folder '{target_path}': {e}"


def write_text_file(file_path: str, content: str) -> str:
    """Creates or overwrites a text file with UTF-8 encoding."""
    target_path = _resolve_path(file_path)
    try:
        # Ensure parent directories exist before opening the file
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote {len(content)} characters to '{target_path}'."
    except Exception as e:
        return f"Failed to write file '{target_path}': {e}"


def copy_file(source_path: str, destination_path: str) -> str:
    """Copies a file from source_path to destination_path, preserving metadata."""
    src = _resolve_path(source_path)
    dst = _resolve_path(destination_path)
    try:
        # If destination is an existing folder, keep the original filename inside it
        if os.path.isdir(dst):
            dst = os.path.join(dst, os.path.basename(src))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        return f"Copied '{src}' -> '{dst}'."
    except Exception as e:
        return f"Failed to copy file: {e}"


def move_file(source_path: str, destination_path: str) -> str:
    """Moves (cuts and pastes) a file from source_path to destination_path."""
    src = _resolve_path(source_path)
    dst = _resolve_path(destination_path)
    try:
        if os.path.isdir(dst):
            dst = os.path.join(dst, os.path.basename(src))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(src, dst)
        return f"Moved '{src}' -> '{dst}'."
    except Exception as e:
        return f"Failed to move file: {e}"


def run_python_script(script_path: str) -> str:
    """Executes a local .py script after asking the human user for permission."""
    target_script = _resolve_path(script_path)
    if not os.path.isfile(target_script):
        return f"Error: Script '{target_script}' does not exist."

    # Human-in-the-loop (HITL) safety guard: never let an LLM run arbitrary scripts blindly
    print(f"\n[SAFETY CHECK] The LLM wants to execute: {target_script}")
    confirm = input("Allow execution? (y/n): ").strip().lower()
    if confirm not in ("y", "yes"):
        return "Execution cancelled by user."

    try:
        result = subprocess.run(
            [sys.executable, target_script],
            cwd=os.path.dirname(target_script),
            capture_output=True,
            text=True,
            timeout=60,
        )
        output = (result.stdout + "\n" + result.stderr).strip()
        return f"Script finished (exit code {result.returncode}):\n{output}"
    except Exception as e:
        return f"Error running script: {e}"


def run_windows_command(command: str) -> str:
    """Runs a Windows Command Prompt (cmd.exe) command inside CURRENT_DIR.
    Examples: 'dir', 'ipconfig', 'systeminfo', 'tasklist', 'whoami', 'echo hello'.
    """
    print(f"\n[WINDOWS CMD] Running '{command}' inside '{CURRENT_DIR}'...")
    try:
        # ['cmd.exe', '/c', command] tells Windows Command Prompt to:
        #   /c -> Carry out the command specified by the string and then terminate.
        #   cwd -> Set the working directory where the command runs.
        #   capture_output=True -> Capture both stdout (normal output) and stderr (errors).
        result = subprocess.run(
            ["cmd.exe", "/c", command],
            cwd=CURRENT_DIR,
            capture_output=True,
            text=True,
            timeout=120,
        )
        output = (result.stdout + "\n" + result.stderr).strip()
        if result.returncode == 0:
            return f"Windows command succeeded:\n{output}"
        return f"Windows command failed (exit code {result.returncode}):\n{output}"
    except FileNotFoundError:
        return "Error: 'cmd.exe' was not found. Are you running this on Windows?"
    except Exception as e:
        return f"Error running Windows command: {e}"


# Dispatcher Dictionary: Maps the string name returned by the LLM (e.g., "create_folder")
# to the actual callable Python function object in memory.
TOOLS_MAP = {
    "create_folder": create_folder,
    "write_text_file": write_text_file,
    "copy_file": copy_file,
    "move_file": move_file,
    "run_python_script": run_python_script,
    "run_windows_command": run_windows_command,
}


# ==============================================================================
# SECTION 2: JSON TOOL SCHEMAS (THE "MENU" SENT TO THE LLM)
# ==============================================================================
# When you use `ollama.chat(tools=[my_func])`, the SDK silently inspects your Python
# function's type hints and docstrings and converts them into this exact JSON format.
# Writing it manually shows you the exact OpenAI/Ollama tool specification.
#
# Structure rules:
# - "type": Must be "function"
# - "name": Must match the exact key in TOOLS_MAP
# - "description": Crucial! The LLM reads this to decide *when* to use the tool.
# - "parameters": Standard JSON Schema defining expected arguments and types.

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "create_folder",
            "description": "Create a new folder or directory and switch the active working directory into it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "folder_path": {
                        "type": "string",
                        "description": "Full path (e.g., 'C:/my_project') or relative folder name.",
                    }
                },
                "required": ["folder_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_text_file",
            "description": "Create a new text file or overwrite an existing file with text content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Name or path of the file (e.g., 'notes.txt').",
                    },
                    "content": {
                        "type": "string",
                        "description": "The text content to write into the file.",
                    },
                },
                "required": ["file_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "copy_file",
            "description": "Copy a file from source_path to destination_path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source_path": {
                        "type": "string",
                        "description": "Path to the existing file.",
                    },
                    "destination_path": {
                        "type": "string",
                        "description": "Target file or folder path.",
                    },
                },
                "required": ["source_path", "destination_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_file",
            "description": "Move (cut and paste) a file from source_path to destination_path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source_path": {
                        "type": "string",
                        "description": "Path to the existing file.",
                    },
                    "destination_path": {
                        "type": "string",
                        "description": "Target file or folder path.",
                    },
                },
                "required": ["source_path", "destination_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python_script",
            "description": "Safely execute a local .py script after user confirmation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "script_path": {
                        "type": "string",
                        "description": "Path to the .py script.",
                    }
                },
                "required": ["script_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_windows_command",
            "description": (
                "Run a Windows Command Prompt (cmd.exe) command in the active folder. "
                "Use this for Windows CLI tasks like 'dir', 'ipconfig', 'systeminfo', "
                "'tasklist', 'whoami', 'findstr', 'where', 'uv init', or 'pip list'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The Windows cmd.exe command string to execute.",
                    }
                },
                "required": ["command"],
            },
        },
    },
]


# ==============================================================================
# SECTION 3: RAW HTTP CLIENT (REPLACES `import ollama`)
# ==============================================================================


def call_llm_api(messages: list, tools: list, toolmsg=False) -> dict:
    """Sends a raw HTTP POST request containing JSON to Ollama's REST API.
    Returns the parsed JSON response as a standard Python dictionary.
    """
    # 1. Construct the JSON payload expected by Ollama's /api/chat endpoint
    payload = {
        "model": MODEL_NAME,
        "messages": messages,  # Entire conversation history so far
        "tools": tools,        # The JSON schema of available tools
        "stream": False,       # False = wait for full response instead of token-by-token chunks
    }

    # 2. Serialize Python dict -> JSON formatted string -> UTF-8 encoded bytes
    json_bytes = json.dumps(payload).encode("utf-8")

    # 3. Build the HTTP POST request object with proper Content-Type header
    request = urllib.request.Request(
        url=OLLAMA_API_URL,
        data=json_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    # 4. Send the request over localhost HTTP and parse the JSON response

    if toolmsg:
        print(f"{'='*70}\n[LLM PAYLOAD] {json.dumps(payload, indent=4)} \n[END]\n{'='*70}")

    try:
        with urllib.request.urlopen(request) as response:
            raw_response = response.read().decode("utf-8")
            return json.loads(raw_response)
    except urllib.error.URLError as e:
        print(f"\n[CONNECTION ERROR] Could not reach Ollama at {OLLAMA_API_URL}.")
        print(f"Details: {e}")
        print("Tip: Make sure Ollama is running ('ollama serve' or Ollama desktop app).")
        sys.exit(1)


# ==============================================================================
# SECTION 4: THE AGENT LOOP (CONVERSATION + TOOL EXECUTION CYCLE)
# ==============================================================================


def main():
    print("=" * 70)
    print(f" Pure Python LLM Tool-Calling Demo | Model: {MODEL_NAME}")
    print(f" Active Directory: {CURRENT_DIR}")
    print(" Try asking: 'List files using dir' or 'Check my IP config'")
    print(" Type 'exit' or 'quit' to stop.")
    print("=" * 70)

    # `messages` is the stateless LLM's memory. Because HTTP APIs have no memory
    # between requests, we must send the full `messages` list on every turn.
    messages = [
        {
            "role": "system",
            "content": (
                "You are a local Windows assistant equipped with file system and Windows CMD tools. "
                "When the user asks to inspect files, check system/network info, or run Windows commands, "
                "call the appropriate tool. After receiving the tool output, summarize the result clearly."
            ),
        }
    ]
    n_iter = 0
    while True:
        try:
            user_input = input(f"\nYou [{os.path.basename(CURRENT_DIR)}]> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        # STEP 1: Add the user's message to conversation history
        messages.append({"role": "user", "content": user_input})

        # STEP 2: Send conversation history + tool schemas to the LLM
        print(f"\n{'='*70}\n{'='*10}>>[{n_iter} STEP 1] Sending user input to LLM for processing...")
        api_response = call_llm_api(messages=messages, tools=TOOLS_SCHEMA)
        print(f"{'='*70}\n[RAW LLM RESPONSE] {json.dumps(api_response, indent=2)} \n[RESPONSE ENDS]\n{'='*70}")
        assistant_message = api_response.get("message", {})

        # STEP 3: Check if the LLM decided to call a tool instead of replying with text.
        # We use a `while` loop because an LLM might chain multiple tool calls in a row
        # (e.g., first `create_folder`, then `write_text_file` inside that folder).
        while assistant_message.get("tool_calls"):
            # IMPORTANT: Save the assistant's tool-call request into `messages`.
            # The LLM needs to see its own request in history to match it with the tool output.
            messages.append(assistant_message)

            # An LLM can request multiple tools simultaneously in a single turn
            for tool_call in assistant_message["tool_calls"]:
                func_info = tool_call.get("function", {})
                func_name = func_info.get("name")
                func_args = func_info.get("arguments", {})

                # Defensive parsing: Ollama usually returns `arguments` as a dict,
                # while OpenAI-compatible APIs return it as a JSON-encoded string.
                if isinstance(func_args, str):
                    func_args = json.loads(func_args)

                print(f"\n[LLM REQUESTED TOOL] -> {func_name}")
                print(f"[ARGUMENTS]          -> {func_args}")

                # Look up the Python function in TOOLS_MAP and call it with unpacked **kwargs
                func = TOOLS_MAP.get(func_name)
                if func:
                    tool_output = func(**func_args)
                else:
                    tool_output = f"Error: Tool '{func_name}' does not exist."

                print(f"[TOOL RESULT]\n{tool_output}\n")

                # STEP 4: Append the tool's execution result back to `messages` with role="tool"
                tool_message = {
                    "role": "tool",
                    "name": func_name,
                    "content": str(tool_output),
                }
                messages.append(tool_message)

            # STEP 5: Send the updated `messages` (now containing the tool output) back to the LLM.
            # The LLM will read the tool output and either:
            #   a) Call another tool (re-entering the `while` loop), OR
            #   b) Generate a final human-readable answer (exiting the `while` loop).
            
            print(f"\n{'='*70}\n{'='*10}>>[{n_iter} STEP 2] Re-Sending updated TOOL CALLING messages to LLM: {tool_message}...")

            api_response = call_llm_api(messages=messages, tools=TOOLS_SCHEMA, toolmsg=True)
            assistant_message = api_response.get("message", {})

        # STEP 6: Print the LLM's final natural-language answer and save it to history
        final_reply = assistant_message.get("content", "")
        print(f"\nAssistant> {final_reply}")
        messages.append({"role": "assistant", "content": final_reply})
        n_iter += 1


if __name__ == "__main__":
    main()
