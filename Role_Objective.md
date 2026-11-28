# Role & Objective
Act as a Senior Agentic AI and AI Systems Architect and Python Developer. Design and write a modular, production-grade Python application for an **Agentic Financial Market & Sentiment Analysis Loop** covering Global and Indian markets (NSE/BSE). Use only Local Models for Agentic loop `qwen3:4b-instruct`, `ProsusAI/finbert` to run only on CPU mode with 8 GB of RAM. Beginner/intermittent friendly with optimized python coding with each line comments for debugging or edditing in future

# Core Workflow & Architecture
1. **Input & Web Scraping Layer:**
   - Accept dynamic user search queries (e.g., `"gold latest news"`, `"TCS recent update"`) alongside a static list of target financial news URLs (e.g., Moneycontrol, NSE/BSE announcements, Economic Times, Reuters).
   - Scrape/fetch recent articles published within the **Latest news and last 24 hours (T-1 day to present)** using Playwright/BeautifulSoup or search APIs.
   - Clean and deduplicate scraped text before passing it to the LLM.

2. **Agentic Orchestration (`qwen3:4b-instruct` via Ollama):**
   - Initialize a local Ollama client running `qwen3:4b-instruct` with strict **Tool Calling (Function Calling)** enabled.
   - **Agent Task:** Read the scraped news, extract key financial events, summarize them concisely, and autonomously invoke the `update_news_csv` tool.
   - **Tool Specification (`update_news_csv`):** 
     - Appends or updates records in a local `financial_news_summary.csv` file.
     - Required CSV columns: `timestamp`, `query_or_source`, `headline`, `summary`, `entities_mentioned`, `sentiment_label`, `sentiment_score`.
     - Must prevent duplicate entries based on headline/URL hashing.

3. **Parallel Sentiment Analysis (`ProsusAI/finbert`):**
   - Run a local HuggingFace `FinBERT` model (`ProsusAI/finbert`) **asynchronously / in parallel** (using `asyncio`, `concurrent.futures.ThreadPoolExecutor`, or multiprocessing) alongside or immediately upon news ingestion.
   - Analyze the raw/summarized financial text to output sentiment (`Positive`, `Negative`, `Neutral`) and confidence probabilities.
   - Synchronize FinBERT's sentiment results back into the corresponding row in `financial_news_summary.csv`.

4. **Observability & Comprehensive Logging:**
   - Implement structured logging (using Python's built-in `logging`) that writes to both the console and a rotating log file (`agent_activity.log`).
   - Explicitly log:
     - Scraping start/end times, URLs visited, and article counts.
     - Every LLM reasoning step and token/latency metrics.
     - Every **Tool Call** (tool name, input arguments passed by `qwen3:4b-instruct`, `ProsusAI/finbert`, and execution status/output).
     - FinBERT batch processing times and sentiment scores.
     - Any errors, retries, or timeouts.

# Technical & Project Setup Requirements
- **Package & Environment Management:** Use `uv` (`uv init`, `uv add`, `uv run`) with a modern `pyproject.toml` configuration.
- **Coding:** Intermittent friendly with optimized python coding with each line comments for debugging or edditing in future, more on structural programming. Create the `structure.md` file to show the programming structures, functions explanation, contants and key variables and use cases.
- **Language & Stack:** Python 3.11+, `ollama`, `transformers`, `torch`, `playwright`, `beautifulsoup4`, `pandas`, `logging`.
- **Structure:** Provide a very clean project directory layout for beginner/intermittent friendly (`pyproject.toml`, `src/` or modular files: `scraper.py`, `tools.py`, `sentiment.py`, `agent.py`, `main.py`).
- **Error Handling:** Include fallback handling in case `qwen3:4b-instruct` outputs malformed JSON for tool calls or if a webpage blocks scraping.

# Deliverables
1. Step-by-step `uv` initialization and dependency installation commands (including `uv run playwright install chromium`).
2. Brief architecture diagram (ASCII) showing the parallel execution flow.
3. Complete `pyproject.toml` and well-commented, runnable code for all modules.
4. Command to execute the pipeline via `uv run main.py`.
