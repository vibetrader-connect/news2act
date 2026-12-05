# Local Voice Agent: the big picture

The cycle is **microphone → speech-to-text → LLM with tool loop → text-to-speech**, built on Python's built-in `urllib` only (no LLM SDKs). The three files are above.

```
voice_assistant/
├── voice_agent.py      # entry point: voice loop, HTTP client, tool loop, history
├── tools.py            # 8 tool functions, TOOLS_MAP, CURRENT_DIR, media staging, safety hook
└── tools_schema.json   # tool definitions the LLM reads
```

It also writes `voice_agent.log` and `conversation_history.json` at runtime.

## Setup and run

```
pip install sounddevice scipy pyttsx3
ollama pull gemma4:e2b
ollama pull qwen3:4b-instruct
python voice_agent.py                 # voice mode (press Enter, then speak)
python voice_agent.py --text          # typing fallback
python voice_agent.py --model qwen3:4b-instruct
```

You can type `/help` in the app to see commands such as `/image`, `/audio`, `/model`, `/text`, `/voice` and `/clear`.

## What I built, and why

- **Adding a tool takes two steps.** Write a function in `tools.py` with the `@register_tool` decorator, then add its entry to `tools_schema.json`. At startup the agent cross-checks both files and warns about any mismatch.
- **Images and audio for `gemma4:e2b`.** I added two tools, `load_image` and `load_audio`, plus the `/image` and `/audio` commands. Images are sent in the `images` field of `/api/chat`. Audio goes through the transcription endpoint, because that is the route Ollama documents. Direct audio input in `/api/chat` is not documented, so I did not rely on it.
- **Confirmation** (**HITL**: a human approves risky actions). For `run_python_script` and destructive commands, type `y`/`n`, or press Enter and say "yes" or "no". Overwriting an existing file also asks first. Anything unclear counts as NO.
- **Voice output.** The system prompt asks for short, markdown-free replies. A cleaner also strips markdown and cuts long text before `pyttsx3` speaks it, while the full text stays on screen.
- **Resilience.** The agent handles silent audio, empty transcripts, Ollama outages, HTTP errors, bad tool-argument JSON and a missing microphone. If a turn fails, the history rolls back.

## Two bugs I fixed from your originals

- Exit detection compared the raw transcript, so a spoken "Exit." (with a full stop) never matched. It now ignores punctuation.
- `sounddevice` raises `OSError`, not `ImportError`, when the PortAudio audio driver is missing. My first draft would have crashed before text mode could start, so the import now catches both.

## What I tested, and what I could not

I tested the helpers, the file tools, the multipart upload, the bad-JSON recovery, and the full agent loop against a mock Ollama server. The loop test covered tool chaining, image routing, the audio-to-transcript flow, HTTP 500 and connection refused, and spoken and typed confirmations. All passed.

I could not test real Windows microphone, `pyttsx3` or `cmd.exe` behaviour. I changed `run_windows_command` to use `shell=True`, because passing `['cmd.exe', '/c', command]` as a list garbles commands that contain quotes, such as `dir "C:\Program Files"`. Please try a quoted path on your machine first.

## Facts I checked

- Ollama's transcription endpoint takes WAV files with model and language options, and splits audio longer than 30 seconds at pauses. [Ollama OpenAI-compatibility docs](https://docs.ollama.com/api/openai-compatibility)
- Gemma 4 audio is single-channel at 16 kHz, with a 30-second maximum clip length, which is why recording is set to 16 kHz and 8 seconds. [Gemma audio docs](https://ai.google.dev/gemma/docs/capabilities/audio)
- Ollama also has a local `/v1/audio/speech` endpoint. It could later replace `pyttsx3`, which would remove one dependency.

## Risk table (**FMEA**: failure mode and effects analysis)

S = severity, O = occurrence, D = detection difficulty (1–10). **RPN** (risk priority number) = S × O × D. These scores are my own estimates, so adjust them to your risk tolerance.

| Failure mode | S | O | D | RPN | Mitigation in code | Suggested next step |
|---|---|---|---|---|---|---|
| Background voice says "yes" to a destructive action | 9 | 3 | 5 | 135 | Unclear answers count as NO; typed `y`/`n` is available | Require typed confirmation for destructive commands |
| LLM requests a harmful command or path | 9 | 4 | 3 | 108 | Destructive-command regex, overwrite prompts, 60 s and 120 s timeouts | Limit file tools to one workspace folder |
| Silence or noise produces a made-up transcript | 5 | 5 | 3 | 75 | Loudness gate, `--language en` | Tune `SILENCE_RMS_THRESHOLD` for your microphone |
| Ollama down, model not pulled, or timeout | 6 | 4 | 2 | 48 | Startup check, error message, history rollback | None |
| Small model sends malformed tool arguments | 4 | 5 | 2 | 40 | Arguments validated and the error returned to the model; 8-step loop limit | None |
| Long conversation overflows context | 5 | 3 | 3 | 45 | History capped at 40 messages, one image kept | Raise the cap if your context allows |

Which upgrade should come next: a sandbox folder with typed-only confirmation for destructive actions, or hands-free listening so you no longer press Enter?