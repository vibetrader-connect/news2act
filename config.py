"""config.py -- the ONE place for every setting (paths, URLs, model names, limits).

Beginner tip: if you want to change behaviour (more articles, other feeds, a different
model), edit THIS file only. No other module contains hard-coded settings.
"""
from pathlib import Path  # Path = safe, cross-platform file paths
from datetime import timedelta, timezone  # used to build the India Standard Time zone

# ----------------------------------------------------------------------------------
# 1. PATHS (all created automatically at runtime)
# ----------------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent  # folder that contains this file (project root)
DATA_DIR = BASE_DIR / "data"  # folder for the output CSV
LOG_DIR = BASE_DIR / "logs"  # folder for the rotating log file
CSV_PATH = DATA_DIR / "financial_news_summary.csv"  # the file the agent tool writes to
LOG_PATH = LOG_DIR / "agent_activity.log"  # the rotating activity log

# ----------------------------------------------------------------------------------
# 2. TIME SETTINGS
# ----------------------------------------------------------------------------------
IST = timezone(timedelta(hours=5, minutes=30))  # India has no daylight saving, so a fixed offset is safe
LOOKBACK_HOURS = 24  # "T-1 day to present" window; override with --hours on the command line

# ----------------------------------------------------------------------------------
# 3. INPUTS: DYNAMIC QUERIES + STATIC SOURCES
# ----------------------------------------------------------------------------------
DEFAULT_QUERIES = ["gold latest news", "TCS recent update"]  # used when you pass no --query

# Google News RSS template: {q} = url-encoded query. "when:1d" asks Google for the last day only.
GNEWS_URL = "https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
GNEWS_TIME_FILTER = "when:1d"  # appended to every Google News query (keeps results fresh)

# Static sources. kind = "rss"  -> an RSS/XML feed (fast, has publish dates, rarely blocked)
#                 kind = "gnews" -> a Google News RSS search restricted to a site/topic
#                 kind = "html" -> a normal web page (best effort; falls back to Playwright)
# NOTE: publishers change feed URLs sometimes. A dead URL is logged and skipped, never fatal.
STATIC_SOURCES = [
    {"name": "Moneycontrol Latest", "kind": "rss", "url": "https://www.moneycontrol.com/rss/latestnews.xml"},
    {"name": "Moneycontrol Business", "kind": "rss", "url": "https://www.moneycontrol.com/rss/business.xml"},
    {"name": "ET Markets", "kind": "rss", "url": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"},
    {"name": "ET Stocks", "kind": "rss", "url": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms"},
    {"name": "ET Commodities", "kind": "rss", "url": "https://economictimes.indiatimes.com/markets/commodities/rssfeeds/1808152121.cms"},
    {"name": "Reuters (via Google News)", "kind": "gnews", "query": "site:reuters.com markets OR economy OR commodities"},
    {"name": "NSE/BSE Announcements (via Google News)", "kind": "gnews", "query": "NSE BSE corporate announcement results dividend"},
    {"name": "NSE Announcements page", "kind": "html", "url": "https://www.nseindia.com/companies-listing/corporate-filings-announcements"},
    {"name": "BSE Announcements page", "kind": "html", "url": "https://www.bseindia.com/corporates/ann.html"},
]

# ----------------------------------------------------------------------------------
# 4. SCRAPER LIMITS (keep small: the LLM runs on CPU, so every article costs time)
# ----------------------------------------------------------------------------------
USER_AGENT = (  # pretend to be a normal desktop browser so fewer sites block us
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
REQUEST_TIMEOUT_S = 20  # seconds to wait for one HTTP response
REQUEST_RETRIES = 2  # extra tries after the first failure
RETRY_BACKOFF_S = 2  # seconds to wait before retry (multiplied by attempt number)
POLITE_DELAY_S = 1.0  # pause between sources so we do not hammer websites
USE_PLAYWRIGHT_FALLBACK = True  # if a plain HTTP request is blocked, retry with headless Chromium
PLAYWRIGHT_TIMEOUT_MS = 25000  # max time Chromium may spend loading one page
MAX_ARTICLES_PER_SOURCE = 15  # cap per feed/query before freshness filtering
HTML_DETAIL_FETCH_LIMIT = 6  # for html listing pages: how many article pages we open for date/body
MAX_ARTICLES_PER_RUN = 20  # hard cap of articles sent to the LLM in one run
MAX_CHARS_PER_ARTICLE = 700  # trim each article text (smaller prompt = faster CPU inference)
MIN_LINK_TEXT_CHARS = 30  # on html pages, only links with >= this many characters count as headlines
KEEP_UNDATED = True  # keep articles whose publish time cannot be found (they are logged as undated)
SIMILARITY_THRESHOLD = 0.8  # headlines with word-overlap >= this are treated as near-duplicates

# ----------------------------------------------------------------------------------
# 5. LLM (Ollama, CPU only)
# ----------------------------------------------------------------------------------
OLLAMA_HOST = "http://localhost:11434"  # default address of the local Ollama server
LLM_MODEL = "qwen3:4b-instruct"  # the local model (run `ollama pull qwen3:4b-instruct` once)
LLM_TIMEOUT_S = 600  # CPU generation is slow; allow up to 10 minutes per call
LLM_KEEP_ALIVE = "10m"  # keep the model in RAM for 10 minutes between calls
LLM_OPTIONS = {  # passed straight to Ollama as model options
    "num_ctx": 4096,  # context window; bigger = more RAM. 4096 is a safe size for 8 GB
    "temperature": 0.0,  # 0 = deterministic (best for tool calling / extraction)
    "num_predict": 700,  # max new tokens per reply (stops runaway generation)
    "num_gpu": 0,  # 0 = never offload layers to a GPU -> CPU-only mode
}
AGENT_BATCH_SIZE = 3  # articles per LLM call (small batches keep prompts short on CPU)
AGENT_MAX_STEPS = 3  # max LLM turns per batch (call -> tool result -> maybe another call)
LLM_MAX_RETRIES = 2  # retries for network errors / malformed tool calls before using the fallback
LLM_RETRY_BACKOFF_S = 3  # seconds between LLM retries

# ----------------------------------------------------------------------------------
# 6. FINBERT (HuggingFace transformers, CPU only)
# ----------------------------------------------------------------------------------
FINBERT_MODEL = "ProsusAI/finbert"  # downloaded once (~440 MB) into the HuggingFace cache
FINBERT_BATCH_SIZE = 8  # texts scored per forward pass
FINBERT_MAX_LENGTH = 256  # tokens per text (FinBERT max is 512; 256 is faster and enough for news)
TORCH_NUM_THREADS = 2  # CPU threads for torch (leave the rest for Ollama)

# ----------------------------------------------------------------------------------
# 7. CSV SCHEMA
# ----------------------------------------------------------------------------------
CSV_COLUMNS = [  # the 7 REQUIRED columns come first, in the order you specified
    "timestamp",  # when this row was written (IST, ISO format)
    "query_or_source",  # the user query or static source that found the article
    "headline",  # headline of the article
    "summary",  # short summary written by qwen3 (or the extractive fallback)
    "entities_mentioned",  # companies / tickers / commodities / regulators, separated by "; "
    "sentiment_label",  # Positive / Negative / Neutral (FinBERT) or Pending
    "sentiment_score",  # signed score = P(positive) - P(negative), range -1..+1
    # ---- helper columns (needed for de-duplication and debugging) ----
    "url",  # article link
    "published_at",  # publish time (IST) if known
    "article_hash",  # sha256 fingerprint of the normalised headline (duplicate key)
    "sentiment_confidence",  # FinBERT probability of the winning label, 0..1
    "processed_by",  # "qwen3" = LLM tool call, "fallback" = extractive fallback
]
SENTIMENT_PENDING = "Pending"  # placeholder until FinBERT results are synced

# ----------------------------------------------------------------------------------
# 8. LOGGING
# ----------------------------------------------------------------------------------
LOG_LEVEL = "INFO"  # use "DEBUG" to also see full prompts and raw model replies
LOG_MAX_BYTES = 2_000_000  # rotate the log file after ~2 MB
LOG_BACKUP_COUNT = 3  # keep 3 old log files (agent_activity.log.1, .2, .3)
