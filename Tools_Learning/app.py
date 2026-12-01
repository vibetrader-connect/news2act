import os
import shutil
import subprocess
import streamlit as st
import ollama

MODEL_NAME = "qwen3:4b-instruct"

st.set_page_config(page_title="Local AI LLM File & UV Agent", page_icon="🤖", layout="centered")
st.title("🤖 Local LLM File & UV Assistant")
st.caption(f"Powered by Manjunathan with Ollama (`{MODEL_NAME}`) + Streamlit")

# Track the active project folder across Streamlit reruns
if "current_project_dir" not in st.session_state:
    st.session_state.current_project_dir = os.getcwd()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful local file-system and Python project assistant. "
                "Always use the provided tools when the user asks to create folders, "
                "run uv commands (uv init, uv add, uv sync), or manage text files. "
                "Keep your final responses concise and helpful."
            ),
        }
    ]

# --- Sidebar Status & Setup ---
with st.sidebar:
    st.header("📂 Active Workspace")
    st.code(st.session_state.current_project_dir, language="text")
    manual_dir = st.text_input("Override Active Folder:", value=st.session_state.current_project_dir)
    if st.button("Set Active Folder"):
        if os.path.isdir(manual_dir):
            st.session_state.current_project_dir = manual_dir
            st.success("Active folder updated!")
            st.rerun()
        else:
            st.error("Folder does not exist.")

    st.divider()
    st.markdown("### 💡 Example Prompts")
    st.markdown("- *Create a new project folder in C:/ called my_ai_app*")
    st.markdown("- *Run uv init in the project folder*")
    st.markdown("- *Run uv add ollama streamlit*")
    st.markdown("- *Create a file notes.txt with 'Hello from Qwen3!'*")


# --- Helper to resolve relative paths inside the active workspace ---
def _resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(st.session_state.current_project_dir, path)


# --- Tool Definitions ---
def create_project_folder(folder_name: str, drive_path: str = "C:/") -> str:
    """Create a new project folder on Drive C:/ (or a given base path) and set it as the active workspace.

    Args:
        folder_name: Name of the new project folder to create.
        drive_path: Base directory path, defaults to 'C:/'.
    """
    full_path = os.path.abspath(os.path.join(drive_path, folder_name))
    try:
        os.makedirs(full_path, exist_ok=True)
        st.session_state.current_project_dir = full_path
        return f"Success: Created project folder at '{full_path}' and set it as the active directory."
    except Exception as e:
        return f"Error creating folder '{full_path}': {e}"


def run_uv_command(command: str) -> str:
    """Run a uv command (such as 'uv init', 'uv add ollama', 'uv sync') inside the active project folder.

    Args:
        command: The exact uv command to run (e.g., 'uv init', 'uv add requests', 'uv sync').
    """
    target_dir = st.session_state.current_project_dir
    clean_cmd = command.strip()

    if not clean_cmd.startswith("uv "):
        if clean_cmd == "uv":
            return "Error: Please specify a uv subcommand like 'uv init', 'uv add <pkg>', or 'uv sync'."
        clean_cmd = f"uv {clean_cmd}"

    try:
        result = subprocess.run(
            clean_cmd,
            cwd=target_dir,
            shell=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        output = (result.stdout + "\n" + result.stderr).strip()
        if result.returncode == 0:
            return f"Success running '{clean_cmd}' in '{target_dir}':\n{output}"
        return f"Command failed (code {result.returncode}) in '{target_dir}':\n{output}"
    except Exception as e:
        return f"Error executing '{clean_cmd}': {e}"


def write_text_file(filename: str, content: str) -> str:
    """Create a new text file or overwrite/update an existing file in the active project folder.

    Args:
        filename: Name or relative path of the file (e.g., 'notes.txt' or 'main.py').
        content: The full text content to write into the file.
    """
    target_path = _resolve_path(filename)
    try:
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Success: Saved content to '{target_path}'."
    except Exception as e:
        return f"Error writing file '{target_path}': {e}"


def copy_file(source: str, destination: str) -> str:
    """Copy a file from source path to destination path.

    Args:
        source: Source file path (relative to active folder or absolute).
        destination: Destination file or folder path.
    """
    src_path = _resolve_path(source)
    dst_path = _resolve_path(destination)
    try:
        if os.path.isdir(dst_path):
            dst_path = os.path.join(dst_path, os.path.basename(src_path))
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        shutil.copy2(src_path, dst_path)
        return f"Success: Copied '{src_path}' to '{dst_path}'."
    except Exception as e:
        return f"Error copying file: {e}"


def move_file(source: str, destination: str) -> str:
    """Move (cut and paste) a file from source path to destination path.

    Args:
        source: Source file path (relative to active folder or absolute).
        destination: Destination file or folder path.
    """
    src_path = _resolve_path(source)
    dst_path = _resolve_path(destination)
    try:
        if os.path.isdir(dst_path):
            dst_path = os.path.join(dst_path, os.path.basename(src_path))
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        shutil.move(src_path, dst_path)
        return f"Success: Moved '{src_path}' to '{dst_path}'."
    except Exception as e:
        return f"Error moving file: {e}"


AVAILABLE_TOOLS = {
    "create_project_folder": create_project_folder,
    "run_uv_command": run_uv_command,
    "write_text_file": write_text_file,
    "copy_file": copy_file,
    "move_file": move_file,
}

# --- Render Chat History ---
for msg in st.session_state.messages:
    if msg["role"] in ("user", "assistant") and msg.get("content"):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# --- Handle New Chat Input ---
if prompt := st.chat_input("Ask me to create a C:/ project, run uv init, or manage files..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = ollama.chat(
                model=MODEL_NAME,
                messages=st.session_state.messages,
                tools=list(AVAILABLE_TOOLS.values()),
            )

        # Loop in case the LLM chains multiple tool calls in one turn
        while response.message.tool_calls:
            st.session_state.messages.append(response.message.model_dump())

            for tool_call in response.message.tool_calls:
                func_name = tool_call.function.name
                func_args = tool_call.function.arguments

                with st.status(f"🔧 Tool Triggered: `{func_name}`", expanded=True) as status:
                    st.write("**Arguments:**", func_args)
                    func = AVAILABLE_TOOLS.get(func_name)
                    if func:
                        tool_result = func(**func_args)
                    else:
                        tool_result = f"Error: Unknown tool '{func_name}'."
                    st.write("**Result:**", tool_result)
                    status.update(label=f"✅ Completed: `{func_name}`", state="complete")

                st.session_state.messages.append(
                    {
                        "role": "tool",
                        "tool_name": func_name,
                        "content": str(tool_result),
                    }
                )

            with st.spinner("Generating final reply..."):
                response = ollama.chat(
                    model=MODEL_NAME,
                    messages=st.session_state.messages,
                    tools=list(AVAILABLE_TOOLS.values()),
                )

        final_reply = response.message.content or "Done."
        st.markdown(final_reply)
        st.session_state.messages.append({"role": "assistant", "content": final_reply})
