"""main.py -- entry point.  Run:  uv run main.py  (add --help for options)

Order of work:
    1. scrape + clean + de-duplicate        (scraper.py)
    2. START FinBERT in a background thread  (sentiment.py)   <- runs in parallel with step 3
    3. qwen3 agent loop writes the CSV rows  (agent.py + tools.py)
    4. wait for FinBERT, then sync sentiment into the CSV
"""
from __future__ import annotations  # modern type hints

import argparse  # command-line options
import sys  # exit codes
import time  # total runtime
from concurrent.futures import ThreadPoolExecutor  # runs FinBERT in a background thread

import agent  # LLM tool-calling loop
import config  # settings
import scraper  # news collection
import sentiment  # FinBERT
import tools  # CSV tool + helpers
from logger_setup import get_logger, log_event, setup_logging  # logging helpers


def parse_args() -> argparse.Namespace:
    """Define the command-line interface."""
    parser = argparse.ArgumentParser(description="Agentic financial news + FinBERT sentiment loop (local, CPU-only)")
    parser.add_argument("-q", "--query", action="append",  # can be repeated: -q "gold" -q "TCS"
                        help='search query, e.g. -q "gold latest news" -q "TCS recent update"')
    parser.add_argument("--skip-static", action="store_true", help="only run the queries, skip the static source list")
    parser.add_argument("--hours", type=int, default=config.LOOKBACK_HOURS, help="freshness window in hours (default 24)")
    parser.add_argument("--max-articles", type=int, default=config.MAX_ARTICLES_PER_RUN, help="cap per run (default 20)")
    parser.add_argument("--scrape-only", action="store_true", help="debug: scrape and print, do not call the LLM")
    return parser.parse_args()


def main() -> int:
    """Run the whole pipeline once. Returns a process exit code (0 = ok)."""
    setup_logging()  # console + rotating file
    log = get_logger("main")  # logger name: finagent.main
    args = parse_args()  # read command line
    config.MAX_ARTICLES_PER_RUN = args.max_articles  # allow overriding the cap from the CLI
    queries = args.query or config.DEFAULT_QUERIES  # user queries or defaults
    started = time.perf_counter()  # total timer
    log_event(log, "run_start", queries=queries, hours=args.hours, model=config.LLM_MODEL, finbert=config.FINBERT_MODEL)

    # ---- Step 1: scrape (skips stories already in the CSV) ----
    known = tools.load_known_hashes()  # hashes already stored
    articles = scraper.scrape_all(queries, not args.skip_static, args.hours, known)  # fresh + unique articles
    if not articles:  # nothing new
        log.info("No new articles found. Nothing to do.")
        return 0
    if args.scrape_only:  # debug mode
        for art in articles:
            print(f"[{art.article_id}] {art.source} | {art.published} | {art.title}")
        return 0

    # ---- Step 2 + 3: FinBERT (background thread) in parallel with the qwen3 agent (main thread) ----
    store = sentiment.SentimentStore()  # shared results dictionary
    ctx = tools.ToolContext(articles_by_id={a.article_id: a for a in articles}, sentiment_store=store)  # tool state
    scored = 0  # FinBERT count
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="finbert") as pool:  # one background worker
        finbert_future = pool.submit(sentiment.run_finbert_job, articles, store)  # starts immediately, non-blocking
        stats = agent.run_agent(articles, ctx)  # meanwhile qwen3 works in this thread
        try:
            scored = finbert_future.result()  # wait for FinBERT to finish (re-raises its errors here)
        except Exception as exc:  # FinBERT failed (missing torch, no internet for first download...)
            log_event(log, "finbert_failed", level=40, error=repr(exc),
                      fix="check `uv sync`, internet for first model download, and free RAM")

    # ---- Step 4: copy FinBERT sentiment into rows still marked Pending ----
    synced = tools.sync_sentiment_to_csv(store)  # fill Pending cells

    elapsed = round(time.perf_counter() - started, 1)  # total seconds
    log_event(log, "run_end", articles=len(articles), llm_rows=stats["llm"], fallback_rows=stats["fallback"],
              finbert_scored=scored, sentiment_synced=synced, seconds=elapsed, csv=str(config.CSV_PATH))
    print(f"\nDone in {elapsed}s -> {config.CSV_PATH}\n  articles: {len(articles)} | by qwen3: {stats['llm']} | "
          f"fallback: {stats['fallback']} | FinBERT scored: {scored}")
    return 0


if __name__ == "__main__":  # only when run as a script (not when imported)
    try:
        sys.exit(main())  # run and pass the exit code to the OS
    except KeyboardInterrupt:  # Ctrl+C
        print("\nInterrupted by user.")
        sys.exit(130)  # conventional exit code for Ctrl+C
