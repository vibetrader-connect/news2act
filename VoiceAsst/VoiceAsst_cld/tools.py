"""
tools.py - Tool library for the local voice agent
=================================================

WHAT THIS FILE DOES
-------------------
Holds every action the LLM is allowed to request ("tools") plus small helpers:
path resolution, a safety-confirmation hook (Human-in-the-Loop, "HITL"), and a
queue that stages images / audio so voice_agent.py can send them to the model.

HOW TO ADD A NEW TOOL (2 steps)
-------------------------------
1. Write a function below, add type hints + a docstring, decorate it with
   @register_tool, and make it return a SHORT string.
2. Add a matching entry to tools_schema.json (same "name", same argument names).

voice_agent.py loads both files at start-up and checks that they match, so a
typo in either file produces a clear warning instead of a silent failure.

Example (paste at the bottom of SECTION 2, then add the schema entry):

    @register_tool
    def get_current_time() -> str:
        '''Returns the local date and time.'''
        import datetime
        return datetime.datetime.now().strftime("%A %d %B %Y, %I:%M %p")
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

# =============================================================================
# SECTION 0: SETTINGS  (edit here; no need to touch the functions)
# =============================================================================
MAX_TOOL_OUTPUT_CHARS = 3000          # longest tool result sent back to the LLM
SCRIPT_TIMEOUT_SECONDS = 60           # max run time for run_python_script
COMMAND_TIMEOUT_SECONDS = 120         # max run time for run_windows_command
CONFIRM_OVERWRITE = True              # ask before overwriting an existing file

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")
AUDIO_EXTENSIONS = (".wav",)          # Ollama's transcription endpoint takes WAV
MAX_IMAGE_BYTES = 8 * 1024 * 1024     # 8 MB
MAX_AUDIO_BYTES = 25 * 1024 * 1024    # 25 MB

# Commands matching this pattern need a yes/no confirmation first.
# **Regex** (a text pattern; a "regular expression") - add or remove words as you like.
DESTRUCTIVE_COMMAND_REGEX = re.compile(
    r"(?:^|[\s&|;(])(?:del|erase|rd|rmdir|format|diskpart|shutdown|taskkill|cipher|remove-item|rm)(?=\s|$)"
    r"|\breg\s+delete\b"
    r"|\bsc\s+(?:delete|stop)\b"
    r"|\bnet\s+user\b"
    r"|\bgit\s+(?:reset\s+--hard|clean)\b"
    r"|\brobocopy\b.*\s/(?:mir|purge)\b",
    re.IGNORECASE,
)

# =============================================================================
# SECTION 1: STATE, REGISTRY AND HELPERS
# =============================================================================

# Active working directory, shared by all tools. If the LLM creates a folder in
# step 1, step 2 runs inside it. Use get_current_dir() from other modules:
# `from tools import CURRENT_DIR` would copy the value once and never update.
CURRENT_DIR: str = os.getcwd()

# Dispatcher: tool name (string the LLM sends) -> Python function.
# Filled automatically by the @register_tool decorator below.
TOOLS_MAP: Dict[str, Callable[..., str]] = {}


def register_tool(func: Callable[..., str]) -> Callable[..., str]:
    """Decorator: adds `func` to TOOLS_MAP under its own name."""
    TOOLS_MAP[func.__name__] = func
    return func


def get_current_dir() -> str:
    """Returns the active working directory used by the tools."""
    return CURRENT_DIR


def _set_current_dir(path: str) -> None:
    """Updates the active working directory (absolute path)."""
    global CURRENT_DIR
    CURRENT_DIR = os.path.abspath(path)


def _resolve_path(path: str) -> str:
    """Turns 'notes.txt' into a full path anchored at CURRENT_DIR.

    Handles '~', stray quotes, and forward slashes. Absolute paths such as
    'C:/temp/notes.txt' are kept as they are.
    """
    cleaned = os.path.expanduser(path.strip().strip('"').strip("'"))
    if os.path.isabs(cleaned):
        return os.path.normpath(cleaned)
    return os.path.normpath(os.path.join(CURRENT_DIR, cleaned))


def clip_text(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    """Shortens long text, keeping the start and the end (errors are usually at the end)."""
    text = text.strip()
    if len(text) <= limit:
        return text
    head_len = limit * 2 // 3
    tail_len = limit - head_len
    omitted = len(text) - head_len - tail_len
    return f"{text[:head_len]}\n...[{omitted} characters omitted]...\n{text[-tail_len:]}"


# ---- Human-in-the-Loop (HITL) confirmation hook -----------------------------
# tools.py does not know about microphones. voice_agent.py plugs in a handler
# that accepts a typed y/n OR a spoken yes/no. The default is terminal-only.

ConfirmHandler = Callable[[str, Optional[str]], bool]


def _terminal_confirm(question: str, spoken: Optional[str] = None) -> bool:
    """Default handler: asks a y/n question in the terminal."""
    print(f"\n[SAFETY CHECK] {question}")
    try:
        answer = input("Allow? (y/n): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in ("y", "yes")


_confirm_handler: ConfirmHandler = _terminal_confirm


def set_confirm_handler(handler: ConfirmHandler) -> None:
    """Replaces the confirmation handler (voice_agent.py does this at start-up)."""
    global _confirm_handler
    _confirm_handler = handler


def confirm_action(question: str, spoken: Optional[str] = None) -> bool:
    """Asks the human for permission. Any error counts as 'no' (fail-safe).

    question: full text shown on screen.
    spoken:   shorter sentence for text-to-speech (avoids reading long paths aloud).
    """
    try:
        return bool(_confirm_handler(question, spoken))
    except Exception:
        return False


# ---- Media staging (images / audio for gemma4:e2b) --------------------------


@dataclass
class MediaItem:
    """A file waiting to be sent to the model."""
    kind: str    # "image" or "audio"
    path: str    # absolute path (for display)
    data: bytes  # raw file bytes


_PENDING_MEDIA: List[MediaItem] = []


def stage_media(kind: str, file_path: str) -> Tuple[bool, str]:
    """Validates and reads an image/audio file, then queues it for the next model call.

    Returns (success, message). Used by the load_image / load_audio tools AND by the
    /image and /audio typed commands in voice_agent.py.
    """
    allowed = IMAGE_EXTENSIONS if kind == "image" else AUDIO_EXTENSIONS
    max_bytes = MAX_IMAGE_BYTES if kind == "image" else MAX_AUDIO_BYTES
    path = _resolve_path(file_path)

    if not os.path.isfile(path):
        return False, f"Error: file '{path}' does not exist."
    if not path.lower().endswith(allowed):
        return False, f"Error: unsupported {kind} type. Allowed: {', '.join(allowed)}."
    size = os.path.getsize(path)
    if size == 0 or size > max_bytes:
        return False, f"Error: file size {size} bytes is outside the allowed range (1 to {max_bytes})."
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        return False, f"Error: could not read '{path}': {e}"

    _PENDING_MEDIA.append(MediaItem(kind=kind, path=path, data=data))
    label = "attached to the next message" if kind == "image" else "transcribed and added to the conversation"
    return True, f"Loaded {kind} '{os.path.basename(path)}' ({max(1, size // 1024)} KB); it will be {label}."


def pop_pending_media() -> List[MediaItem]:
    """Returns all queued media and empties the queue."""
    items = list(_PENDING_MEDIA)
    _PENDING_MEDIA.clear()
    return items


def _run_process(args, cwd: str, timeout: int, shell: bool = False) -> Tuple[int, str]:
    """Runs a subprocess and returns (exit_code, clipped stdout+stderr).

    stdin is closed (DEVNULL) so a script or command that asks a question cannot
    hang the assistant. errors='replace' avoids crashes on odd console characters.
    """
    result = subprocess.run(
        args,
        cwd=cwd,
        shell=shell,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
        stdin=subprocess.DEVNULL,
    )
    return result.returncode, clip_text(f"{result.stdout}\n{result.stderr}")


# =============================================================================
# SECTION 2: THE TOOLS  (the LLM never sees this code, only tools_schema.json)
# =============================================================================


@register_tool
def create_folder(folder_path: str) -> str:
    """Creates a directory and makes it the active directory for later tools."""
    target = _resolve_path(folder_path)
    try:
        os.makedirs(target, exist_ok=True)
        _set_current_dir(target)
        return f"Folder created at '{CURRENT_DIR}' and set as the active directory."
    except Exception as e:
        return f"Failed to create folder '{target}': {e}"


@register_tool
def write_text_file(file_path: str, content: str) -> str:
    """Creates or overwrites a UTF-8 text file (asks first if it already exists)."""
    target = _resolve_path(file_path)
    if os.path.isdir(target):
        return f"Error: '{target}' is a folder, not a file."
    if CONFIRM_OVERWRITE and os.path.exists(target):
        if not confirm_action(
            f"The assistant wants to OVERWRITE the existing file: {target}",
            spoken=f"The file {os.path.basename(target)} already exists. Should I overwrite it?",
        ):
            return "Cancelled: the user did not allow overwriting the file."
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote {len(content)} characters to '{target}'."
    except Exception as e:
        return f"Failed to write file '{target}': {e}"


@register_tool
def copy_file(source_path: str, destination_path: str) -> str:
    """Copies a file, preserving metadata (asks first if the destination exists)."""
    src = _resolve_path(source_path)
    dst = _resolve_path(destination_path)
    if not os.path.isfile(src):
        return f"Error: source file '{src}' does not exist."
    if os.path.isdir(dst):  # keep the original file name inside an existing folder
        dst = os.path.join(dst, os.path.basename(src))
    if CONFIRM_OVERWRITE and os.path.exists(dst):
        if not confirm_action(
            f"The assistant wants to OVERWRITE '{dst}' with a copy of '{src}'",
            spoken=f"{os.path.basename(dst)} already exists. Should I overwrite it?",
        ):
            return "Cancelled: the user did not allow overwriting the destination."
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        return f"Copied '{src}' -> '{dst}'."
    except Exception as e:
        return f"Failed to copy file: {e}"


@register_tool
def move_file(source_path: str, destination_path: str) -> str:
    """Moves (cut and paste) a file or folder (asks first if the destination exists)."""
    src = _resolve_path(source_path)
    dst = _resolve_path(destination_path)
    if not os.path.exists(src):
        return f"Error: source '{src}' does not exist."
    if os.path.isdir(dst):
        dst = os.path.join(dst, os.path.basename(src))
    if CONFIRM_OVERWRITE and os.path.exists(dst):
        if not confirm_action(
            f"The assistant wants to move '{src}' onto the EXISTING '{dst}'",
            spoken=f"{os.path.basename(dst)} already exists. Should I replace it?",
        ):
            return "Cancelled: the user did not allow replacing the destination."
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(src, dst)
        return f"Moved '{src}' -> '{dst}'."
    except Exception as e:
        return f"Failed to move file: {e}"


@register_tool
def run_python_script(script_path: str) -> str:
    """Runs a local .py script AFTER the user confirms (typed y/n or spoken yes/no)."""
    target = _resolve_path(script_path)
    if not os.path.isfile(target):
        return f"Error: script '{target}' does not exist."
    if not target.lower().endswith(".py"):
        return "Error: only .py files can be executed with this tool."

    # Human-in-the-loop (HITL): never let an LLM run code without a person saying yes.
    if not confirm_action(
        f"The assistant wants to EXECUTE the Python script: {target}",
        spoken=f"I would like to run the Python script {os.path.basename(target)}. Do you allow it?",
    ):
        return "Execution cancelled by the user."

    try:
        code, output = _run_process([sys.executable, target], os.path.dirname(target), SCRIPT_TIMEOUT_SECONDS)
        return f"Script finished (exit code {code}):\n{output}"
    except subprocess.TimeoutExpired:
        return f"Error: the script was stopped after {SCRIPT_TIMEOUT_SECONDS} seconds."
    except Exception as e:
        return f"Error running script: {e}"


@register_tool
def run_windows_command(command: str) -> str:
    """Runs a Windows cmd.exe command inside CURRENT_DIR (destructive ones need permission).

    Examples: 'dir', 'ipconfig', 'systeminfo', 'tasklist', 'whoami', 'echo hello'.
    """
    if os.name != "nt":
        return "Error: run_windows_command only works on Windows."
    if not command.strip():
        return "Error: the command is empty."

    if DESTRUCTIVE_COMMAND_REGEX.search(command):
        if not confirm_action(
            f"The assistant wants to run a potentially DESTRUCTIVE command: {command}",
            spoken="I would like to run a command that can delete or change things. Do you allow it?",
        ):
            return "Command cancelled by the user."

    print(f"\n[WINDOWS CMD] Running '{command}' inside '{CURRENT_DIR}'...")
    try:
        # shell=True on Windows runs `cmd.exe /c "<command>"` with correct quote handling.
        # (Passing ['cmd.exe', '/c', command] as a list mangles commands that contain "quotes".)
        code, output = _run_process(command, CURRENT_DIR, COMMAND_TIMEOUT_SECONDS, shell=True)
        status = "succeeded" if code == 0 else f"failed (exit code {code})"
        return f"Windows command {status}:\n{output}"
    except subprocess.TimeoutExpired:
        return f"Error: the command was stopped after {COMMAND_TIMEOUT_SECONDS} seconds."
    except Exception as e:
        return f"Error running Windows command: {e}"


@register_tool
def load_image(file_path: str) -> str:
    """Queues an image so voice_agent.py attaches it to the next model message."""
    return stage_media("image", file_path)[1]


@register_tool
def load_audio(file_path: str) -> str:
    """Queues a WAV file so voice_agent.py transcribes it and adds the text to the chat."""
    return stage_media("audio", file_path)[1]
