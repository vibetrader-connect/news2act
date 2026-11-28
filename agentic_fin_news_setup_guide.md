# Setup & Run Guide

**Short version:** install `uv` and Ollama, run `uv sync`, pull the model, run the offline test, then run `uv run main.py`.

## Before you start
- You need an internet connection for the first run only, and about 6 GB of free disk.
- You don't need to install Python separately, because `uv` fetches Python 3.11 for you.
- Ollama must be running while the pipeline runs.

## Step 1: Install the two tools (once)

| Tool | Windows (PowerShell) | Linux / EC2 Ubuntu / macOS |
|---|---|---|
| **uv** (a fast Python package and environment manager) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| **Ollama** (a local server that runs the LLM) | Installer from https://ollama.com/download | Linux: `curl -fsSL https://ollama.com/install.sh \| sh`. macOS: installer from the same page. |

Close and reopen the terminal afterwards. Then check `uv --version` and `ollama --version`.

## Step 2: Set up the project
Unzip `agentic_fin_news.zip`, open a terminal inside the `agentic_fin_news` folder, and run:

```bash
uv sync                                  # creates .venv and installs all libraries (CPU-only torch)
uv run playwright install chromium       # downloads the headless browser used as a fallback
ollama pull qwen3:4b-instruct            # downloads the LLM (~2.5 GB)
```

On Ubuntu or EC2, Chromium may also need system libraries. If you see a missing-library error, run `sudo uv run playwright install-deps chromium`.

## Step 3: Check that Ollama is running
```bash
ollama list
```
The list should include `qwen3:4b-instruct`.
- **Windows and macOS:** the Ollama app must be open in the system tray or menu bar.
- **Linux:** run `systemctl status ollama`, or start it with `ollama serve` in a second terminal.

## Step 4: Run in three stages
Go through these in order, so a failure shows up in a small test instead of a long run.

**A. Test the code logic (no models, no internet, takes seconds):**
```bash
uv run python test_offline.py
```
Expected last line: `34/34 checks passed`.

**B. Test scraping only (no LLM):**
```bash
uv run main.py --scrape-only
```
This prints the fresh articles it found. If it prints nothing, check your internet connection, or check `logs/agent_activity.log` for `source_failed` lines.

**C. First real run, small and quick:**
```bash
uv run main.py -q "gold latest news" --skip-static --max-articles 3
```
The first run is slower because FinBERT downloads (~440 MB) and the LLM loads into RAM. Expect a few minutes on CPU. The end of the output looks like this:
```
Done in 142.3s -> .../data/financial_news_summary.csv
  articles: 3 | by qwen3: 3 | fallback: 0 | FinBERT scored: 3
```

**D. Full run:**
```bash
uv run main.py
uv run main.py -q "Reliance Industries news" -q "crude oil latest news"   # your own queries
```
Press `Ctrl+C` any time to stop.

## Step 5: Check the results
- **Output:** `data/financial_news_summary.csv`. Close it in Excel before the next run, because Windows locks open files.
- **Activity log:** `logs/agent_activity.log`. Search it for these event names:
  - `tool_call`: what qwen3 sent to the tool and the result.
  - `llm_metrics`: tokens, tokens per second, latency.
  - `finbert_batch`: FinBERT timing.
  - `fallback_used`: the LLM missed an article and the rule-based fallback wrote the row.

```powershell
Select-String "tool_call|fallback_used" logs\agent_activity.log     # Windows
```
```bash
grep -E "tool_call|fallback_used" logs/agent_activity.log           # Linux / macOS
```

## If something goes wrong

| What you see | Fix |
|---|---|
| `ollama_unavailable` in the log | Start Ollama and run `ollama pull qwen3:4b-instruct`. The run still finishes in fallback mode. |
| Many `fallback_used` lines | Set `AGENT_BATCH_SIZE = 2` in `config.py`. |
| `finbert_failed` | Run `uv sync` again, and make sure the first download has internet. |
| `playwright_started` errors | Run `uv run playwright install chromium`. |
| A feed shows `source_failed` | The publisher changed the URL. Edit `STATIC_SOURCES` in `config.py`. The run continues anyway. |
| Very slow | Lower `MAX_ARTICLES_PER_RUN` or `MAX_CHARS_PER_ARTICLE` in `config.py`. |
