"""
voice_agent.py - Local Windows voice assistant (Ollama + pure-Python HTTP)
==========================================================================

Cycle:  microphone -> speech-to-text -> LLM (with tool loop) -> text-to-speech

Zero LLM SDKs: all network calls use Python's built-in `urllib.request`.
Extra packages needed:  pip install sounddevice scipy pyttsx3
(numpy is installed automatically as a dependency of scipy and sounddevice.)

Files:
    voice_agent.py     <- this file (entry point)
    tools.py           <- tool functions, TOOLS_MAP, CURRENT_DIR, media staging
    tools_schema.json  <- the tool "menu" the LLM reads

Run:
    python voice_agent.py                      # voice mode, gemma4:e2b
    python voice_agent.py --model qwen3:4b-instruct
    python voice_agent.py --text               # typing instead of speaking
    python voice_agent.py --debug              # show raw requests
"""

from __future__ import annotations

import argparse
import base64
import inspect
import io
import json
import logging
import os
import re
import sys
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

import tools  # our tool library (tools.py)

# Audio hardware libraries are optional at import time, so text mode still works
# on a machine where the microphone libraries are missing or broken.
# (sounddevice raises OSError, not ImportError, when the PortAudio driver is missing.)
try:
    import numpy as np
    import scipy.io.wavfile as wav
    import sounddevice as sd
    AUDIO_IN_AVAILABLE = True
except (ImportError, OSError):
    AUDIO_IN_AVAILABLE = False

# =============================================================================
# SECTION 0: SETTINGS
# =============================================================================
OLLAMA_BASE_URL = "http://localhost:11434"
CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"                        # chat + tool calling
STT_URL = f"{OLLAMA_BASE_URL}/v1/audio/transcriptions"          # speech-to-text
TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"                        # lists installed models

STT_MODEL = "gemma4:e2b"                       # always used for transcription
DEFAULT_CHAT_MODEL = "gemma4:e2b"              # or "qwen3:4b-instruct"
MULTIMODAL_MODELS = {"gemma4:e2b"}             # models allowed to receive images
DEFAULT_STT_LANGUAGE = "en"                    # ISO code; "auto" lets the model guess

SAMPLE_RATE = 16000            # 16 kHz mono is what Gemma audio models expect
RECORD_SECONDS = 8             # per turn (the model takes max 30 s at once)
CONFIRM_RECORD_SECONDS = 4     # for spoken yes/no
SILENCE_RMS_THRESHOLD = 150    # below this (int16 scale) we treat the clip as silence

TTS_RATE = 175                 # words per minute for pyttsx3
MAX_SPOKEN_CHARS = 500         # longer replies are cut for speech (full text stays on screen)

MAX_TOOL_STEPS = 8             # safety stop for endless tool loops
MAX_HISTORY_MESSAGES = 40      # older turns are dropped beyond this
MAX_CONFIRM_ATTEMPTS = 2
KEEP_ALIVE = "30m"             # keeps the model in memory between turns (faster replies)
CHAT_TIMEOUT_SECONDS = 300     # first call can be slow while the model loads
STT_TIMEOUT_SECONDS = 120

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCHEMA_PATH = os.path.join(BASE_DIR, "tools_schema.json")
HISTORY_PATH = os.path.join(BASE_DIR, "conversation_history.json")
LOG_PATH = os.path.join(BASE_DIR, "voice_agent.log")

EXIT_PHRASES = {"exit", "quit", "stop", "goodbye", "good bye"}
YES_WORDS = {"y", "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm", "proceed", "allow", "affirmative"}
NO_WORDS = {"n", "no", "nope", "nah", "not", "cancel", "stop", "deny", "negative", "abort", "dont"}

# Voice-friendly system prompt: the reply is read aloud, so no markdown or dumps.
SYSTEM_PROMPT = (
    "You are a friendly local voice assistant running on a Windows PC. "
    "Your replies are read aloud by a text-to-speech engine, so follow these rules strictly:\n"
    "1. Speak in plain, natural sentences. Keep most answers to one to three short sentences.\n"
    "2. Never use markdown or symbols such as asterisks, backticks, hash signs, bullet dashes, "
    "tables, or code blocks.\n"
    "3. Never read out long file paths, raw command output, or code. Summarise the result instead, "
    "for example 'I created the folder called demo', and say the details are on the screen if needed.\n"
    "4. Say numbers, dates and units the way a person would say them aloud.\n"
    "5. If a request is unclear, ask one short clarifying question.\n\n"
    "Tools: you can create folders, write, copy and move files, run Python scripts, run Windows "
    "commands, and load an image or a WAV audio file. Call a tool whenever the user asks for an "
    "action on the computer, then report the outcome briefly. Scripts, overwrites and risky "
    "commands ask the user for permission by themselves, so never ask for permission in advance. "
    "If the user declines, acknowledge it politely and do not retry."
)

HELP_TEXT = """
Commands (type them at the prompt):
  [Enter]           record your voice (voice mode)
  <any text>        send a typed message
  /image <path>     attach an image to your next message (needs gemma4:e2b)
  /audio <path>     transcribe a .wav file and respond to it
  /model <name>     switch chat model, e.g. /model qwen3:4b-instruct
  /text  /voice     switch input between typing and microphone
  /mute  /unmute    turn spoken replies off or on
  /dir              show the active working folder
  /clear            forget the conversation so far
  /help             show this list
  /quit             exit (saying or typing 'exit' also works)
"""

log = logging.getLogger("voice_agent")


# =============================================================================
# SECTION 1: PURE-PYTHON HTTP CLIENT (urllib only)
# =============================================================================


class OllamaError(Exception):
    """Raised when Ollama cannot be reached or returns an error."""


def _send(request: urllib.request.Request, timeout: float) -> bytes:
    """Sends a request and returns the raw response body, or raises OllamaError."""
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as e:  # must come before URLError (it is a subclass)
        detail = e.read().decode("utf-8", "replace")[:500]
        raise OllamaError(f"Ollama returned HTTP {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise OllamaError(
            f"Cannot reach Ollama at {OLLAMA_BASE_URL} ({e.reason}). "
            "Start it with the Ollama app or 'ollama serve'."
        ) from e
    except OSError as e:  # includes timeouts and dropped connections
        raise OllamaError(f"Request to Ollama failed or timed out: {e}") from e


def _parse_json(raw: bytes) -> Dict[str, Any]:
    """Decodes a JSON response body, or raises OllamaError."""
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise OllamaError(f"Ollama sent a response that is not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise OllamaError("Ollama sent an unexpected JSON structure.")
    return data


def post_json(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    """POSTs a JSON payload and returns the parsed JSON response."""
    request = urllib.request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return _parse_json(_send(request, timeout))


def get_json(url: str, timeout: float = 10) -> Dict[str, Any]:
    """GETs a URL and returns the parsed JSON response."""
    return _parse_json(_send(urllib.request.Request(url=url, method="GET"), timeout))


def build_multipart(fields: Dict[str, str], files: Dict[str, Tuple[str, bytes, str]]) -> Tuple[bytes, str]:
    """Builds a **multipart/form-data** body (the format browsers use to upload files).

    fields: {"model": "gemma4:e2b"}
    files:  {"file": ("mic.wav", wav_bytes, "audio/wav")}
    Returns (body_bytes, content_type_header_value).
    """
    boundary = uuid.uuid4().hex  # random separator that must not appear inside the data
    crlf = b"\r\n"
    body = io.BytesIO()
    for name, value in fields.items():
        body.write(f"--{boundary}\r\n".encode())
        body.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.write(str(value).encode("utf-8") + crlf)
    for name, (filename, data, content_type) in files.items():
        body.write(f"--{boundary}\r\n".encode())
        body.write(f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode())
        body.write(f"Content-Type: {content_type}\r\n\r\n".encode())
        body.write(data + crlf)
    body.write(f"--{boundary}--\r\n".encode())
    return body.getvalue(), f"multipart/form-data; boundary={boundary}"


def transcribe_wav(wav_bytes: bytes, language: Optional[str] = None) -> str:
    """Sends WAV audio to Ollama's /v1/audio/transcriptions and returns the text."""
    fields = {"model": STT_MODEL, "response_format": "json"}
    if language:
        fields["language"] = language
    body, content_type = build_multipart(fields, {"file": ("mic.wav", wav_bytes, "audio/wav")})
    request = urllib.request.Request(
        url=STT_URL, data=body, headers={"Content-Type": content_type}, method="POST"
    )
    data = _parse_json(_send(request, STT_TIMEOUT_SECONDS))
    return str(data.get("text", "")).strip()


def check_ollama(models: List[str]) -> bool:
    """Start-up check: is Ollama running, and are the needed models pulled?"""
    try:
        data = get_json(TAGS_URL)
    except OllamaError as e:
        print(f"[ERROR] {e}")
        return False
    installed = {m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)}
    for name in dict.fromkeys(models):  # unique, keeps order
        if name not in installed:
            print(f"[WARNING] Model '{name}' was not found locally. Run:  ollama pull {name}")
    return True


# =============================================================================
# SECTION 2: AUDIO INPUT, SPEECH OUTPUT AND TEXT CLEAN-UP
# =============================================================================


def record_wav(seconds: float) -> Optional[bytes]:
    """Records from the default microphone. Returns WAV bytes, or None if only silence."""
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="int16")
    sd.wait()
    # RMS = "root mean square", a simple loudness measure of the recording.
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float32)))))
    log.debug("Recording loudness (RMS): %.1f", rms)
    if rms < SILENCE_RMS_THRESHOLD:
        return None
    buffer = io.BytesIO()
    wav.write(buffer, SAMPLE_RATE, audio)
    return buffer.getvalue()


_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def clean_for_speech(text: str) -> str:
    """Removes markdown symbols and shortens long text so pyttsx3 sounds natural."""
    text = _CODE_BLOCK_RE.sub(" (the code is shown on the screen) ", text)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)       # headings
    text = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", text, flags=re.MULTILINE)  # list markers
    text = re.sub(r"https?://\S+", "a link", text)
    text = re.sub(r"[*`#]", "", text)                                       # leftover symbols
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > MAX_SPOKEN_CHARS:
        cut = text[:MAX_SPOKEN_CHARS]
        last_stop = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        text = (cut[: last_stop + 1] if last_stop > 100 else cut) + " The full answer is on the screen."
    return text


class Speaker:
    """Wraps pyttsx3 (Windows text-to-speech) with error recovery."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._engine = None
        if enabled:
            self._init_engine()

    def _init_engine(self) -> None:
        try:
            import pyttsx3  # imported here so text mode works without it
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", TTS_RATE)
        except Exception as e:
            log.warning("Text-to-speech unavailable: %s", e)
            print(f"[WARNING] Text-to-speech is unavailable ({e}). Replies will be text only.")
            self.enabled = False
            self._engine = None

    def say(self, text: str) -> None:
        """Speaks `text` (cleaned). Re-creates the engine once if it fails."""
        spoken = clean_for_speech(text)
        if not self.enabled or not spoken:
            return
        for attempt in (1, 2):
            try:
                self._engine.say(spoken)
                self._engine.runAndWait()
                return
            except Exception as e:  # pyttsx3 can fail after long idle periods
                log.warning("TTS attempt %d failed: %s", attempt, e)
                if attempt == 1:
                    self._init_engine()
                    if not self.enabled:
                        return
        print("[WARNING] Speech failed twice; muting spoken replies. Use /unmute to retry.")
        self.enabled = False


# =============================================================================
# SECTION 3: TOOL PLUMBING (schema loading, argument parsing, execution)
# =============================================================================


def load_tools_schema(path: str) -> List[Dict[str, Any]]:
    """Loads tools_schema.json and keeps only tools that have a Python function."""
    try:
        with open(path, encoding="utf-8") as f:
            schema = json.load(f)
    except FileNotFoundError:
        raise SystemExit(f"[ERROR] {path} not found. Keep it in the same folder as voice_agent.py.")
    except json.JSONDecodeError as e:
        raise SystemExit(f"[ERROR] {path} is not valid JSON: {e}")
    if not isinstance(schema, list):
        raise SystemExit(f"[ERROR] {path} must contain a JSON list of tools.")

    valid: List[Dict[str, Any]] = []
    for item in schema:
        name = item.get("function", {}).get("name") if isinstance(item, dict) else None
        if name in tools.TOOLS_MAP:
            valid.append(item)
        else:
            print(f"[WARNING] Schema tool '{name}' has no function in tools.py; it was skipped.")
    for name in tools.TOOLS_MAP:
        if name not in {t["function"]["name"] for t in valid}:
            print(f"[WARNING] tools.py function '{name}' has no entry in tools_schema.json; the LLM cannot use it.")
    return valid


def parse_tool_arguments(raw: Any) -> Tuple[Dict[str, Any], Optional[str]]:
    """Normalises tool arguments. Returns (args_dict, error_message_or_None).

    Ollama usually sends a dict; OpenAI-style servers send a JSON string.
    """
    if raw is None or raw == "":
        return {}, None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as e:
            return {}, f"the tool arguments were not valid JSON ({e}). Please call the tool again with valid JSON."
    if not isinstance(raw, dict):
        return {}, "the tool arguments must be a JSON object of name/value pairs."
    return raw, None


def execute_tool_call(call: Dict[str, Any]) -> Tuple[str, Dict[str, Any], str]:
    """Runs one tool call requested by the LLM. Never raises; returns (name, args, result_text)."""
    function_info = call.get("function", {}) if isinstance(call, dict) else {}
    name = str(function_info.get("name", ""))
    args, error = parse_tool_arguments(function_info.get("arguments"))
    if error:
        return name, args, f"Error: {error}"

    func = tools.TOOLS_MAP.get(name)
    if func is None:
        return name, args, f"Error: tool '{name}' does not exist. Available: {', '.join(tools.TOOLS_MAP)}."
    try:
        inspect.signature(func).bind(**args)  # checks argument names before calling
    except TypeError as e:
        return name, args, f"Error: wrong arguments for '{name}': {e}"
    try:
        return name, args, tools.clip_text(str(func(**args)))
    except Exception as e:
        log.exception("Tool '%s' crashed", name)
        return name, args, f"Error: tool '{name}' crashed: {e}"


# =============================================================================
# SECTION 4: SMALL TEXT HELPERS
# =============================================================================


def normalise(text: str) -> str:
    """Lower-cases and strips punctuation, e.g. 'Exit.' -> 'exit'."""
    return re.sub(r"[^a-z ]", "", text.lower().replace("'", "")).strip()


def is_exit_phrase(text: str) -> bool:
    """True if the user said or typed an exit word (punctuation-proof)."""
    return normalise(text) in EXIT_PHRASES


def parse_yes_no(text: str) -> Optional[bool]:
    """Returns True for yes, False for no, None if unclear or mixed."""
    words = set(normalise(text).split())
    said_yes, said_no = bool(words & YES_WORDS), bool(words & NO_WORDS)
    if said_yes == said_no:  # both or neither -> ambiguous
        return None
    return said_yes


def save_history(messages: List[Dict[str, Any]], path: str) -> None:
    """Saves the conversation as JSON (images are removed to keep the file small)."""
    slim = [{k: v for k, v in m.items() if k != "images"} for m in messages]
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(slim, f, indent=2, ensure_ascii=False)
    except OSError as e:
        log.warning("Could not save history: %s", e)


def load_history(path: str) -> Optional[List[Dict[str, Any]]]:
    """Loads a saved conversation, or returns None if missing or damaged."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) and data else None
    except (OSError, json.JSONDecodeError):
        return None


# =============================================================================
# SECTION 5: THE AGENT (conversation state + voice cycle + tool loop)
# =============================================================================


class VoiceAgent:
    """Owns the conversation `messages`, the models, and the voice/text modes."""

    def __init__(self, model: str, schema: List[Dict[str, Any]], text_mode: bool,
                 mute: bool, language: Optional[str], debug: bool, resume: bool) -> None:
        self.model = model
        self.schema = schema
        self.language = None if language in (None, "", "auto") else language
        self.debug = debug
        self.voice_input = AUDIO_IN_AVAILABLE and not text_mode
        self.speaker = Speaker(enabled=not mute)
        if not AUDIO_IN_AVAILABLE and not text_mode:
            print("[WARNING] sounddevice/scipy/numpy not installed; starting in text mode.")

        # `messages` is the LLM's only memory: the HTTP API is stateless, so the whole
        # list is sent on every request.
        self.messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if resume:
            saved = load_history(HISTORY_PATH)
            if saved:
                saved[0] = self.messages[0]  # always use the current system prompt
                self.messages = saved
                print(f"[INFO] Resumed {len(saved) - 1} earlier messages.")

        tools.set_confirm_handler(self.confirm)  # plug in typed-or-spoken confirmation

    # ----- confirmation (HITL) -------------------------------------------------

    def confirm(self, question: str, spoken: Optional[str] = None) -> bool:
        """Asks permission by typing y/n, or by pressing Enter and saying yes/no.

        Anything unclear is treated as NO (fail-safe).
        """
        print(f"\n[SAFETY CHECK] {question}")
        self.speaker.say((spoken or question) + " Please say yes or no.")
        hint = "Type y/n" + (", or press [Enter] and say yes or no" if self.voice_input else "")
        for _ in range(MAX_CONFIRM_ATTEMPTS):
            try:
                answer = input(f"{hint}: ").strip()
            except (EOFError, KeyboardInterrupt):
                return False
            if answer:
                decision = parse_yes_no(answer)
            elif self.voice_input:
                decision = self._listen_yes_no()
            else:
                decision = None
            if decision is not None:
                return decision
            print("I did not catch a clear yes or no.")
        print("No clear answer, so I will treat that as NO.")
        return False

    def _listen_yes_no(self) -> Optional[bool]:
        """Records a short clip and interprets it as yes/no."""
        text = self._listen(CONFIRM_RECORD_SECONDS, label="yes or no")
        return parse_yes_no(text) if text else None

    # ----- listening -----------------------------------------------------------

    def _listen(self, seconds: float = RECORD_SECONDS, label: str = "now") -> Optional[str]:
        """Records, checks for silence, transcribes. Returns text or None on any problem."""
        print(f"[MIC] Listening for {seconds:g} seconds - speak {label}...")
        try:
            wav_bytes = record_wav(seconds)
        except Exception as e:  # PortAudioError, no device, permission denied...
            log.exception("Microphone error")
            print(f"[ERROR] Microphone problem: {e}\n        Switching to text mode (use /voice to retry).")
            self.voice_input = False
            return None
        if wav_bytes is None:
            print("[MIC] I only heard silence. Check your microphone and try again.")
            return None

        print("[...] Transcribing")
        try:
            text = transcribe_wav(wav_bytes, self.language)
        except OllamaError as e:
            print(f"[ERROR] {e}")
            return None
        if not text:
            print("[MIC] I could not make out any words. Please try again.")
            return None
        print(f"You: {text}")
        return text

    # ----- media -------------------------------------------------------------

    def _media_payload(self) -> Tuple[str, List[str]]:
        """Turns queued media into (extra_text, base64_images) for the next message.

        Images go in the message's `images` field (/api/chat format). Audio is transcribed
        first, because Ollama documents audio input through the transcription endpoint.
        """
        extra: List[str] = []
        images: List[str] = []
        for item in tools.pop_pending_media():
            name = os.path.basename(item.path)
            if item.kind == "image":
                if self.model in MULTIMODAL_MODELS:
                    images.append(base64.b64encode(item.data).decode("ascii"))
                    extra.append(f"[Image attached: {name}]")
                else:
                    print(f"[WARNING] '{self.model}' cannot see images. Use /model {DEFAULT_CHAT_MODEL}.")
                    extra.append(f"[An image '{name}' was loaded but this model cannot view images.]")
            elif item.kind == "audio":
                try:
                    transcript = transcribe_wav(item.data, self.language)
                    extra.append(f"[Transcript of audio file '{name}']: {transcript or '(no speech found)'}")
                except OllamaError as e:
                    extra.append(f"[Audio file '{name}' could not be transcribed: {e}]")
        return "\n".join(extra), images

    # ----- LLM calls -----------------------------------------------------------

    def _messages_for_model(self) -> List[Dict[str, Any]]:
        """Copy of history; images are removed if the current model cannot use them."""
        if self.model in MULTIMODAL_MODELS:
            return self.messages
        return [{k: v for k, v in m.items() if k != "images"} for m in self.messages]

    def _chat(self) -> Dict[str, Any]:
        """One request to Ollama /api/chat. Returns the assistant message dict."""
        payload = {
            "model": self.model,
            "messages": self._messages_for_model(),
            "tools": self.schema,
            "stream": False,       # wait for the full answer
            "keep_alive": KEEP_ALIVE,
        }
        if self.debug:
            shown = [{k: ("<base64 image>" if k == "images" else v) for k, v in m.items()} for m in payload["messages"]]
            log.debug("LLM request:\n%s", json.dumps({**payload, "messages": shown, "tools": "<schema>"}, indent=2))
        data = post_json(CHAT_URL, payload, CHAT_TIMEOUT_SECONDS)
        message = data.get("message")
        if not isinstance(message, dict):
            raise OllamaError(f"Unexpected reply from Ollama (no 'message'): {str(data)[:200]}")
        if self.debug:
            log.debug("LLM response:\n%s", json.dumps(message, indent=2)[:3000])
        return message

    def _run_tool_loop(self) -> str:
        """Chat -> (tool calls -> results -> chat)* -> final text answer."""
        for _ in range(MAX_TOOL_STEPS):
            assistant = self._chat()
            calls = assistant.get("tool_calls") or []
            if not calls:
                return str(assistant.get("content") or "").strip()

            # The LLM must see its own tool request in history to match it with the results.
            self.messages.append(assistant)
            for call in calls:
                name, args, result = execute_tool_call(call)
                print(f"\n[TOOL] {name}({args})\n[RESULT] {result}\n")
                # 'tool_name' is the current Ollama field; 'name' is kept for older versions.
                self.messages.append({"role": "tool", "tool_name": name, "name": name, "content": result})

            # If a tool staged an image/audio, hand it to the model as a follow-up message.
            extra, images = self._media_payload()
            if extra or images:
                message: Dict[str, Any] = {"role": "user", "content": extra or "Here is the file you loaded."}
                if images:
                    message["images"] = images
                self.messages.append(message)
        return "I stopped because I made too many tool calls in a row. Please try a simpler request."

    def _trim_history(self) -> None:
        """Keeps memory use bounded: one image in history, and a maximum message count."""
        seen_newest_image = False
        for message in reversed(self.messages):
            if "images" in message:
                if seen_newest_image:
                    message.pop("images")
                seen_newest_image = True
        while len(self.messages) > MAX_HISTORY_MESSAGES:
            # Cut whole turns: drop everything up to the next user message (index 0 = system).
            next_user = next((i for i in range(2, len(self.messages)) if self.messages[i]["role"] == "user"), None)
            if next_user is None:
                break
            del self.messages[1:next_user]

    def handle_turn(self, user_text: str) -> str:
        """Processes one user message end-to-end and returns the final reply text."""
        extra, images = self._media_payload()
        content = f"{user_text}\n\n{extra}" if extra else user_text
        user_message: Dict[str, Any] = {"role": "user", "content": content}
        if images:
            user_message["images"] = images
        self.messages.append(user_message)

        reply = self._run_tool_loop() or "Done."
        self.messages.append({"role": "assistant", "content": reply})
        self._trim_history()
        return reply

    # ----- commands and main loop ---------------------------------------------

    def handle_command(self, command: str) -> Tuple[bool, Optional[str]]:
        """Runs a /command. Returns (keep_running, optional_text_to_send_to_the_LLM)."""
        parts = command.split(maxsplit=1)
        name = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if name in ("/quit", "/exit"):
            return False, None
        if name == "/help":
            print(HELP_TEXT)
        elif name == "/dir":
            print(f"Active folder: {tools.get_current_dir()}")
        elif name == "/clear":
            self.messages = [self.messages[0]]
            print("Conversation cleared.")
        elif name == "/mute":
            self.speaker.enabled = False
            print("Spoken replies are off.")
        elif name == "/unmute":
            self.speaker = Speaker(enabled=True)
            print("Spoken replies are on." if self.speaker.enabled else "Speech is not available.")
        elif name == "/text":
            self.voice_input = False
            print("Text input mode.")
        elif name == "/voice":
            self.voice_input = AUDIO_IN_AVAILABLE
            print("Voice input mode." if self.voice_input else "Audio libraries are missing; staying in text mode.")
        elif name == "/model":
            if arg:
                self.model = arg
                note = "" if arg in MULTIMODAL_MODELS else " (text only: it cannot view images)"
                print(f"Chat model is now '{arg}'{note}.")
            else:
                print(f"Current chat model: {self.model}")
        elif name == "/image":
            print(tools.stage_media("image", arg)[1])
        elif name == "/audio":
            ok, message = tools.stage_media("audio", arg)
            print(message)
            if ok:
                return True, "Please respond to the audio recording I just attached."
        else:
            print(f"Unknown command '{name}'. Type /help.")
        return True, None

    def _get_user_input(self) -> Optional[str]:
        """Returns typed text, or a voice transcript, or None if nothing was received."""
        folder = os.path.basename(tools.get_current_dir()) or tools.get_current_dir()
        if self.voice_input:
            prompt = f"\n[{folder}] Press [Enter] to speak, or type a message / command: "
        else:
            prompt = f"\nYou [{folder}]> "
        typed = input(prompt).strip()
        if typed:
            return typed
        return self._listen() if self.voice_input else None

    def _banner(self) -> None:
        mode = "VOICE (press Enter, then speak)" if self.voice_input else "TEXT (type your messages)"
        print("=" * 70)
        print(f" Local Voice Agent | chat model: {self.model} | speech-to-text: {STT_MODEL}")
        print(f" Active folder : {tools.get_current_dir()}")
        print(f" Input mode    : {mode}")
        print(f" Spoken replies: {'ON' if self.speaker.enabled else 'OFF'}")
        print(f" Tools loaded  : {', '.join(t['function']['name'] for t in self.schema)}")
        print(" Say or type 'exit' to quit. Type /help for commands.")
        print("=" * 70)

    def run(self) -> None:
        """The main loop: input -> LLM/tools -> speak. Runs until the user quits."""
        self._banner()
        while True:
            try:
                user_text = self._get_user_input()
            except (KeyboardInterrupt, EOFError):
                print("\nExiting...")
                break
            if not user_text:
                continue
            if is_exit_phrase(user_text):
                print("Goodbye!")
                break
            if user_text.startswith("/"):
                keep_running, follow_up = self.handle_command(user_text)
                if not keep_running:
                    break
                if not follow_up:
                    continue
                user_text = follow_up

            checkpoint = len(self.messages)  # lets us undo a half-finished turn
            try:
                reply = self.handle_turn(user_text)
            except OllamaError as e:
                del self.messages[checkpoint:]
                print(f"\n[ERROR] {e}")
                self.speaker.say("Sorry, I could not reach the language model.")
                continue
            except KeyboardInterrupt:
                del self.messages[checkpoint:]
                print("\n[INFO] Turn cancelled.")
                continue

            print(f"\nAssistant> {reply}")
            self.speaker.say(reply)

        save_history(self.messages, HISTORY_PATH)


# =============================================================================
# SECTION 6: ENTRY POINT
# =============================================================================


def setup_logging(debug: bool) -> None:
    """Writes details to voice_agent.log; shows only warnings on screen (everything with --debug)."""
    log.setLevel(logging.DEBUG)
    file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG if debug else logging.WARNING)
    console.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    log.addHandler(file_handler)
    log.addHandler(console)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local Windows voice assistant (Ollama, pure-Python HTTP).")
    parser.add_argument("--model", default=DEFAULT_CHAT_MODEL, help="chat model (default: %(default)s)")
    parser.add_argument("--text", action="store_true", help="type instead of using the microphone")
    parser.add_argument("--mute", action="store_true", help="do not speak replies")
    parser.add_argument("--language", default=DEFAULT_STT_LANGUAGE, help="speech language code, or 'auto'")
    parser.add_argument("--resume", action="store_true", help="continue the previous saved conversation")
    parser.add_argument("--debug", action="store_true", help="show raw LLM requests and responses")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    # Prevents UnicodeEncodeError on older Windows consoles.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    setup_logging(args.debug)

    schema = load_tools_schema(SCHEMA_PATH)
    if not check_ollama([STT_MODEL, args.model]):
        return 1

    agent = VoiceAgent(
        model=args.model, schema=schema, text_mode=args.text, mute=args.mute,
        language=args.language, debug=args.debug, resume=args.resume,
    )
    agent.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
