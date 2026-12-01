import os
import shutil
import subprocess
import sys
import ollama

MODEL_NAME = "qwen3:4b-instruct"

# Tracks the active working directory so sequential commands stay in the right folder
CURRENT_DIR = os.getcwd()


def _resolve_path(path: str) -> str:
    """Resolve relative paths against CURRENT_DIR."""
    if os.path.isabs(path):
        return path
    return os.path.join(CURRENT_DIR, path)


# ==============================================================================
# 1. DEFINE PYTHON TOOLS (WITH TYPE HINTS & DOCSTRINGS FOR QWEN3)
# ==============================================================================


def create_folder(folder_path: str) -> str:
    """Create a new folder or directory (including parent folders if needed) and switch into it.

    Args:
        folder_path: Full path (e.g., 'C:/my_project') or relative folder name.
    """
    global CURRENT_DIR
    target_path = _resolve_path(folder_path)
    try:
        os.makedirs(target_path, exist_ok=True)
        CURRENT_DIR = os.path.abspath(target_path)
        return f"Folder created at '{CURRENT_DIR}' and set as active directory."
    except Exception as e:
        return f"Failed to create folder '{target_path}': {e}"


def write_text_file(file_path: str, content: str) -> str:
    """Create a new text file or overwrite/update an existing file with the provided text content.

    Args:
        file_path: Name or path of the text file (e.g., 'notes.txt' or 'C:/my_project/data.txt').
        content: The text content to write into the file.
    """
    target_path = _resolve_path(file_path)
    try:
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote {len(content)} characters to '{target_path}'."
    except Exception as e:
        return f"Failed to write file '{target_path}': {e}"


def copy_file(source_path: str, destination_path: str) -> str:
    """Copy a file from source_path to destination_path.

    Args:
        source_path: Path to the existing file you want to copy.
        destination_path: Target file path or target folder path.
    """
    src = _resolve_path(source_path)
    dst = _resolve_path(destination_path)
    try:
        if os.path.isdir(dst):
            dst = os.path.join(dst, os.path.basename(src))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        return f"Copied '{src}' -> '{dst}'."
    except Exception as e:
        return f"Failed to copy file: {e}"


def move_file(source_path: str, destination_path: str) -> str:
    """Move (cut and paste) a file from source_path to destination_path.

    Args:
        source_path: Path to the existing file you want to move.
        destination_path: Target file path or target folder path.
    """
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
    """Safely execute a local Python script after asking the user for terminal confirmation.

    Args:
        script_path: Path to the .py script to execute.
    """
    target_script = _resolve_path(script_path)
    if not os.path.isfile(target_script):
        return f"Error: Script '{target_script}' does not exist."

    # Human-in-the-loop safety check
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


def run_terminal_command(command: str) -> str:
    """Run a terminal command (such as 'uv init', 'uv add ollama', 'uv sync') in the active folder.

    Args:
        command: The shell/terminal command to execute.
    """
    print(f"\n[TERMINAL] Running '{command}' inside '{CURRENT_DIR}'...")
    try:
        result = subprocess.run(
            command,
            cwd=CURRENT_DIR,
            shell=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        output = (result.stdout + "\n" + result.stderr).strip()
        if result.returncode == 0:
            return f"Command succeeded:\n{output}"
        return f"Command failed (exit code {result.returncode}):\n{output}"
    except Exception as e:
        return f"Error running terminal command: {e}"


# Registry mapping function names to callable Python functions
TOOLS_MAP = {
    "create_folder": create_folder,
    "write_text_file": write_text_file,
    "copy_file": copy_file,
    "move_file": move_file,
    "run_python_script": run_python_script,
    "run_terminal_command": run_terminal_command,
}


# ==============================================================================
# 2. INTERACTIVE TERMINAL CHAT LOOP
# ==============================================================================


def main():
    print("=" * 65)
    print(f" Local AI File & Terminal Agent | Model: {MODEL_NAME}")
    print(f" Active Directory: {CURRENT_DIR}")
    print(" Type 'exit' or 'quit' to stop.")
    print("=" * 65)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a local computer assistant with file system and terminal tools. "
                "When asked to create folders, write files, copy/move files, run scripts, "
                "or run terminal commands (like uv init, uv add, uv sync), call the appropriate tool. "
                "Always confirm what you did clearly after the tool finishes."
            ),
        }
    ]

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

        messages.append({"role": "user", "content": user_input})

        # Step 1: Send conversation + tools to qwen3:4b-instruct
        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            tools=list(TOOLS_MAP.values()),
        )

        # Step 2: Check if the LLM requested one or more tool calls
        while response.message.tool_calls:
            # Save the assistant's tool-call request into conversation history
            messages.append(response.message.model_dump())

            for tool_call in response.message.tool_calls:
                func_name = tool_call.function.name
                func_args = tool_call.function.arguments

                print(f"\n[Tool Triggered: {func_name}]")
                print(f"[Arguments: {func_args}]")

                func = TOOLS_MAP.get(func_name)
                if func:
                    tool_output = func(**func_args)
                else:
                    tool_output = f"Error: Tool '{func_name}' is not registered."

                print(f"[Tool Output: {tool_output}]")

                # Step 3: Feed the tool result back to the LLM
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": func_name,
                        "content": str(tool_output),
                    }
                )

            # Step 4: Ask the LLM to inspect the tool output and respond (or call another tool)
            response = ollama.chat(
                model=MODEL_NAME,
                messages=messages,
                tools=list(TOOLS_MAP.values()),
            )

        # Step 5: Print the final natural-language answer
        assistant_reply = response.message.content
        print(f"\nAssistant> {assistant_reply}")
        messages.append({"role": "assistant", "content": assistant_reply})


if __name__ == "__main__":
    main()
