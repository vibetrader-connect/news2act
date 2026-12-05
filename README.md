# Agentic Financial News, Sentiment Loop, Tools, Images, Voice assistance and PAL

Creater: vmanjunathan@gmail.com
MMYYYY: 122026

**Big picture:** 
 - Scrape fresh news → qwen3 summarises and *calls a tool* that writes a CSV → FinBERT scores sentiment *in parallel* → sentiment is merged back into the same CSV. Everything is local and CPU-only.
 - Voice Assitance
 - Tooling 

---

## 1. Folder layout for Agentic news Loop

Note: Any file or folder ends with _exp ==> it is duplicated file from original for experiment purpoose

```
agentic_fin_news/
├── pyproject.toml        # dependencies + CPU-only torch index (uv reads this)
├── main.py               # ENTRY POINT: orchestrates the 4 steps below
├── config.py             # ALL settings/constants (edit here, nowhere else)
├── logger_setup.py       # console + rotating-file logging, log_event() helper
├── scraper.py            # fetch -> clean -> 24h filter -> de-duplicate
├── agent.py              # qwen3 tool-calling loop + malformed-JSON fallbacks
├── tools.py              # update_news_csv tool, CSV writer, sentiment sync
├── sentiment.py          # FinBERT wrapper + thread-safe result store
├── test_offline.py       # 34 logic checks using fakes (no Ollama/torch/internet)
├── structure.md          # this file
├── data/                 # (auto) financial_news_summary.csv
└── logs/                 # (auto) agent_activity.log (+ rotated .1 .2 .3)
```

# 1.1 Folder Layout for Tooling, voice Assistance, PAL-LLM
```
agentic_fin_news/
|__Tools_Learning         # Experiments about tools and functions, PAL-LLM
|__Voice_Asst             # Experiments about voice assitance, image, audio inputs

```

## 2. Execution flow (parallel part marked ║)

```
 uv run main.py -q "gold latest news" -q "TCS recent update"
        │
        ▼
 [1] scraper.scrape_all()  ── Google News RSS (queries) + static RSS/HTML sources
        │   HTTP ─blocked?→ Playwright Chromium ─fails?→ skip + log
        │   clean → keep last 24h → de-duplicate → skip hashes already in CSV → cap 20
        ▼
   list[Article]  (each has article_id 1..N, article_hash)
        │
        ├────────────────────────────┬──────────────────────────────┐
        ▼  main thread               ║  background thread           
 [3] agent.run_agent()               ║  [2] sentiment.run_finbert_job()
   batch of 3 articles → qwen3       ║    load FinBERT (CPU)
   → tool call update_news_csv       ║    score headline+snippet in batches of 8
   → tools.write_row() → CSV row     ║    → SentimentStore[article_hash]
     (sentiment = "Pending" or       ║
      already filled from store)     ║
        └────────────────────────────┴──────────────────────────────┘
                                     ▼
 [4] tools.sync_sentiment_to_csv()  → fills remaining "Pending" cells
                                     ▼
              data/financial_news_summary.csv  +  logs/agent_activity.log
```

## 3. Modules, functions and what they do

### config.py (no functions — constants only; see section 4)

### logger_setup.py
| Function | Purpose |
|---|---|
| `setup_logging()` | Creates console + `RotatingFileHandler` once (safe to call twice). |
| `get_logger(name)` | Returns `finagent.<name>` logger. |
| `log_event(logger, event, level=INFO, **fields)` | One greppable line: `event \| {json}`. |

### scraper.py
| Function / class | Purpose |
|---|---|
| `Article` (dataclass) | One news item: title, url, source, query_or_source, published, text, article_hash, article_id. |
| `normalize_headline()` / `make_article_hash()` | Lower-case, strip punctuation → sha256 (16 hex). Duplicate key. |
| `clean_text()` | Remove HTML/entities/whitespace; trim to `MAX_CHARS_PER_ARTICLE`. |
| `parse_date()` | RSS or ISO date → IST-aware datetime (or `None`). |
| `is_fresh()` | True if inside the lookback window (undated → `KEEP_UNDATED`). |
| `headline_similarity()` | Jaccard word overlap for near-duplicate detection. |
| `PlaywrightFetcher` | Lazy headless Chromium; `get()`, `close()`. Only starts if HTTP is blocked. |
| `fetch_text()` | HTTP GET with retries/backoff → Playwright fallback → `None`. 404/410 are final. |
| `parse_feed()` | RSS XML → `Article` list (handles Google News `- Publisher` suffix). |
| `parse_listing_page()` | HTML page → (headline, url) pairs. |
| `parse_article_page()` | Article HTML → (body, publish date) via meta tags / JSON-LD / `<p>`. |
| `scrape_gnews()` / `scrape_rss()` / `scrape_html()` | One scraper per source kind. |
| `dedupe_articles()` | Exact, URL, near-duplicate and already-in-CSV removal. |
| `balance_by_label()` | Round-robin cap so one source cannot dominate. |
| `scrape_all()` | Public entry point; logs start/end, per-source counts and timings. |

### sentiment.py
| Function / class | Purpose |
|---|---|
| `SentimentStore` | Thread-safe dict: `put(hash, result)`, `get(hash)`, `len()`. |
| `FinBertAnalyzer.load()` | Loads tokenizer + model on CPU; sets torch threads. |
| `FinBertAnalyzer.predict(texts)` | Batches → softmax → `{label, score, confidence, probs}`; logs batch time. |
| `FinBertAnalyzer.unload()` | Frees RAM before/while the LLM runs. |
| `run_finbert_job(articles, store)` | Background job used by `main.py`. |

### tools.py
| Function | Purpose |
|---|---|
| `TOOL_SCHEMAS` | JSON schema of `update_news_csv` sent to qwen3 (article_id, headline, summary, entities_mentioned). |
| `ToolContext` | Shared state: `articles_by_id`, `sentiment_store`. |
| `write_row()` | Upsert into CSV; duplicate = same hash **or** same URL → update, never second row. |
| `sync_sentiment_to_csv()` | Fills `Pending` sentiment cells from FinBERT results. |
| `load_known_hashes()` | Hashes already stored (used by scraper to skip old stories). |
| `tool_update_news_csv()` | Validates model arguments (coerces `"2"`→2, string→list) then calls `write_row`. |
| `execute_tool_call()` | Dispatcher; unknown tools / crashes return an error dict instead of raising. |

### agent.py
| Function | Purpose |
|---|---|
| `safe_json_loads()` | JSON parse with repair (fences, trailing commas, single quotes). |
| `extract_tool_calls_from_text()` | Recovers `<tool_call>{…}</tool_call>` or bare JSON from plain text. |
| `guess_entities()` | Rule-based entities for the fallback path. |
| `call_llm()` | `client.chat()` with retries + token/latency metrics logged. |
| `build_user_prompt()` | Numbered article block sent to the model. |
| `process_batch()` | Mini agent loop: call → tool(s) → result back → repeat; then fallback for misses. |
| `fallback_write()` | Extractive summary + guessed entities, no LLM. |
| `run_agent()` | Preflight (`client.show`), loop over batches; if Ollama is down everything uses the fallback. |

### main.py
| Function | Purpose |
|---|---|
| `parse_args()` | `-q/--query` (repeatable), `--skip-static`, `--hours`, `--max-articles`, `--scrape-only`. |
| `main()` | Runs steps 1→4; FinBERT in `ThreadPoolExecutor(max_workers=1)`. Returns exit code. |

## 4. Key constants (all in config.py)

| Constant | Default | Meaning / when to change |
|---|---|---|
| `LOOKBACK_HOURS` | 24 | Freshness window (or `--hours`). |
| `DEFAULT_QUERIES` | gold / TCS | Used when no `-q` is passed. |
| `STATIC_SOURCES` | 9 entries | Add/remove feeds. `kind` = `rss`, `gnews`, `html`. |
| `MAX_ARTICLES_PER_RUN` | 20 | Raise only if your CPU is fast; each article costs LLM time. |
| `MAX_CHARS_PER_ARTICLE` | 700 | Smaller = faster prompts. |
| `KEEP_UNDATED` | True | Set False to drop articles with no publish time. |
| `LLM_MODEL` | `qwen3:4b-instruct` | Ollama tag. |
| `LLM_OPTIONS` | ctx 4096, temp 0, `num_gpu` 0 | CPU-only, deterministic. |
| `AGENT_BATCH_SIZE` | 3 | Articles per LLM call. |
| `AGENT_MAX_STEPS` | 3 | Max LLM turns per batch. |
| `LLM_MAX_RETRIES` | 2 | Retries before fallback. |
| `FINBERT_BATCH_SIZE` / `FINBERT_MAX_LENGTH` | 8 / 256 | Speed vs. memory. |
| `TORCH_NUM_THREADS` | 2 | CPU threads for torch; rest left for Ollama. |
| `CSV_COLUMNS` | 12 columns | First 7 are the required ones. |
| `USE_PLAYWRIGHT_FALLBACK` | True | Chromium retry for blocked pages. |

## 5. Key variables to watch while debugging

| Variable | Where | What it tells you |
|---|---|---|
| `candidates` → `fresh` → `unique` → `final` | `scrape_all` | How many articles survive each filter (see `scrape_end` log). |
| `handled` / `expected` | `process_batch` | Which article IDs the model saved vs. which it missed. |
| `calls` + `origin` | `process_batch` | `native` = clean tool call; `text_parsed` = repaired from text. |
| `retries_left` | `process_batch` | Corrective retries remaining. |
| `store` (`SentimentStore`) | `main` | FinBERT results by `article_hash`. |
| `llm_ready` | `run_agent` | False → Ollama down/model missing → fallback for all. |

## 6. CSV schema (`data/financial_news_summary.csv`)

| Column | Notes |
|---|---|
| `timestamp` | Row write time (IST). |
| `query_or_source` | The query or static source that found the article. |
| `headline`, `summary`, `entities_mentioned` | From qwen3 (or fallback). Entities separated by `; `. |
| `sentiment_label` | `Positive` / `Negative` / `Neutral` (FinBERT) or `Pending`. |
| `sentiment_score` | **Signed:** P(positive) − P(negative), −1…+1. |
| `url`, `published_at`, `article_hash` | Helper columns; hash/URL drive duplicate protection. |
| `sentiment_confidence` | Probability of the winning FinBERT label, 0…1. |
| `processed_by` | `qwen3` or `fallback`. |

## 7. Use cases

| Goal | Command |
|---|---|
| Default run (2 default queries + all static sources) | `uv run main.py` |
| Specific stocks/commodities | `uv run main.py -q "Reliance Industries news" -q "crude oil latest news"` |
| Only my queries (faster) | `uv run main.py -q "gold latest news" --skip-static` |
| Check what the scraper finds, no LLM | `uv run main.py --scrape-only` |
| Wider window | `uv run main.py --hours 48` |
| Verify code logic without models | `uv run python test_offline.py` |

## 8. Troubleshooting

| Symptom | Likely cause → fix |
|---|---|
| Log: `ollama_unavailable` | Start Ollama; `ollama pull qwen3:4b-instruct`. Run continues in fallback mode. |
| Many `fallback_used` lines | Model skipped tool calls → lower `AGENT_BATCH_SIZE` to 2; check `llm_reasoning` lines. |
| `playwright_started` fails | `uv run playwright install chromium`. |
| `source_failed` for a feed | Publisher changed/blocked the URL → fix in `STATIC_SOURCES`; run continues. |
| `finbert_failed` | Run `uv sync`; first run needs internet to download ~440 MB. |
| `PermissionError` on CSV (Windows) | Close the CSV in Excel while the pipeline runs. |
| Very slow LLM | Lower `MAX_ARTICLES_PER_RUN`, `MAX_CHARS_PER_ARTICLE`, or `num_ctx`. |
