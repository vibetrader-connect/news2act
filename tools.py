"""tools.py -- everything the agent is ALLOWED to do (the 'tools') plus CSV helpers.

Main pieces:
    TOOL_SCHEMAS            JSON description of update_news_csv that is sent to qwen3
    execute_tool_call()     validates the model's arguments and runs the tool safely
    write_row()             the real CSV writer (upsert + duplicate protection)
    sync_sentiment_to_csv() copies FinBERT results into rows still marked 'Pending'
"""
from __future__ import annotations  # modern type hints

import os  # os.replace = atomic file swap
import threading  # lock so two threads never write the CSV at once
from dataclasses import dataclass  # small container for shared state
from datetime import datetime  # timestamps

import pandas as pd  # table handling

import config  # settings
from logger_setup import get_logger, log_event  # logging helpers
from scraper import Article  # the Article dataclass
from sentiment import SentimentStore  # FinBERT result store

log = get_logger("tools")  # logger name: finagent.tools
CSV_LOCK = threading.RLock()  # re-entrant lock guarding every CSV read/write


# ==================================================================================
# 1. SHARED CONTEXT PASSED TO EVERY TOOL CALL
# ==================================================================================
@dataclass
class ToolContext:
    """What a tool needs besides the model's arguments."""

    articles_by_id: dict[int, Article]  # article_id (shown to the LLM) -> full Article
    sentiment_store: SentimentStore  # FinBERT results (may still be filling up)


# ==================================================================================
# 2. TOOL SCHEMA (what qwen3 sees). Sentiment is NOT requested: FinBERT owns it.
# ==================================================================================
TOOL_SCHEMAS = [{
    "type": "function",  # Ollama/OpenAI style function tool
    "function": {
        "name": "update_news_csv",  # name the model must use
        "description": (  # the model reads this to decide when to call the tool
            "Save ONE news article to the local CSV file. Call it once for every article. "
            "Do not include sentiment; a separate model adds it."
        ),
        "parameters": {  # JSON-Schema of the arguments
            "type": "object",
            "properties": {
                "article_id": {"type": "integer", "description": "The number in [brackets] before the article."},
                "headline": {"type": "string", "description": "Clean one-line headline of the article."},
                "summary": {"type": "string", "description": "Factual summary, max 40 words: who, what, numbers."},
                "entities_mentioned": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Companies, tickers, commodities, indices, regulators, people mentioned.",
                },
            },
            "required": ["article_id", "headline", "summary", "entities_mentioned"],  # all four are mandatory
        },
    },
}]


# ==================================================================================
# 3. CSV HELPERS
# ==================================================================================
def _read_csv() -> pd.DataFrame:
    """Load the CSV (or an empty table with the right columns). Everything is read as text."""
    if config.CSV_PATH.exists() and config.CSV_PATH.stat().st_size > 0:  # file exists and is not empty
        df = pd.read_csv(config.CSV_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")  # all text
        for col in config.CSV_COLUMNS:  # add any column that an older file version lacks
            if col not in df.columns:
                df[col] = ""
        return df[config.CSV_COLUMNS]  # enforce column order
    return pd.DataFrame(columns=config.CSV_COLUMNS)  # brand-new empty table


def _write_csv(df: pd.DataFrame) -> None:
    """Write atomically: save to a temp file, then swap, so a crash never corrupts the CSV."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)  # make data/ if missing
    tmp_path = config.CSV_PATH.with_suffix(".tmp")  # temporary file next to the real one
    df.to_csv(tmp_path, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows the rupee sign
    os.replace(tmp_path, config.CSV_PATH)  # atomic swap (fails on Windows if Excel has the file open)


def load_known_hashes() -> set[str]:
    """All article hashes already stored. The scraper uses this to skip old stories."""
    with CSV_LOCK:  # safe against concurrent writes
        df = _read_csv()
    return set(df["article_hash"].tolist()) - {""}  # drop empty strings


def _clean_cell(value: str) -> str:
    """Make a value safe for one CSV cell (no newlines, trimmed)."""
    return " ".join(str(value).split())  # collapses newlines/tabs/multiple spaces


def _as_entity_list(value) -> list[str]:
    """Accept a list OR a comma/semicolon string (small models do both) and return a clean list."""
    if isinstance(value, str):  # e.g. "TCS, Infosys; Nifty IT"
        value = value.replace(";", ",").split(",")  # unify separators
    if not isinstance(value, (list, tuple)):  # None or something odd
        return []
    seen, out = set(), []  # keep order, remove repeats
    for item in value:
        name = _clean_cell(item)  # clean each name
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out[:12]  # cap to keep cells readable


# ==================================================================================
# 4. THE REAL WRITER (used by the tool AND by the fallback path)
# ==================================================================================
def write_row(article: Article, headline: str, summary: str, entities: list[str],
              store: SentimentStore, processed_by: str) -> dict:
    """Insert a new row, or update the existing row with the same hash/URL. Returns a result dict."""
    sentiment = store.get(article.article_hash)  # FinBERT may already have scored this article
    now = datetime.now(config.IST).isoformat(timespec="seconds")  # row timestamp (IST)
    row = {  # the new/updated values
        "timestamp": now,
        "query_or_source": article.query_or_source,
        "headline": _clean_cell(headline) or article.title,  # never store an empty headline
        "summary": _clean_cell(summary),
        "entities_mentioned": "; ".join(entities),
        "sentiment_label": sentiment["label"] if sentiment else config.SENTIMENT_PENDING,
        "sentiment_score": str(sentiment["score"]) if sentiment else "",
        "url": article.url,
        "published_at": article.published.isoformat(timespec="seconds") if article.published else "",
        "article_hash": article.article_hash,
        "sentiment_confidence": str(sentiment["confidence"]) if sentiment else "",
        "processed_by": processed_by,
    }
    with CSV_LOCK:  # only one writer at a time
        df = _read_csv()  # current file contents
        same = (df["article_hash"] == article.article_hash) | ((df["url"] == article.url) & (df["url"] != ""))  # duplicate test
        if same.any():  # we already have this story -> UPDATE, never add a second row
            idx = df.index[same][0]  # first matching row
            for col, val in row.items():
                if col in ("sentiment_label", "sentiment_score", "sentiment_confidence") and not sentiment:
                    continue  # do not erase an existing sentiment with 'Pending'
                df.at[idx, col] = val
            status = "updated"
        else:  # new story -> APPEND
            new_df = pd.DataFrame([row], columns=config.CSV_COLUMNS)  # one-row table in the right column order
            df = new_df if df.empty else pd.concat([df, new_df], ignore_index=True)  # avoid concat on empty frame
            status = "inserted"
        _write_csv(df)  # save to disk
        total_rows = len(df)  # for the log
    log_event(log, "csv_write", status=status, article_id=article.article_id, hash=article.article_hash,
              processed_by=processed_by, total_rows=total_rows)
    return {"status": status, "article_id": article.article_id, "rows_in_csv": total_rows}


def sync_sentiment_to_csv(store: SentimentStore) -> int:
    """Fill 'Pending' sentiment cells from FinBERT results. Returns number of rows updated."""
    updated = 0  # counter
    with CSV_LOCK:
        df = _read_csv()
        for idx, row in df.iterrows():  # every stored row
            if row["sentiment_label"] not in ("", config.SENTIMENT_PENDING):  # already scored
                continue
            result = store.get(row["article_hash"])  # look up FinBERT result by hash
            if result is None:  # FinBERT never scored it (e.g. FinBERT crashed)
                continue
            df.at[idx, "sentiment_label"] = result["label"]
            df.at[idx, "sentiment_score"] = str(result["score"])
            df.at[idx, "sentiment_confidence"] = str(result["confidence"])
            updated += 1
        if updated:  # only touch the disk if something changed
            _write_csv(df)
    log_event(log, "sentiment_sync", rows_updated=updated, finbert_results=len(store))
    return updated


# ==================================================================================
# 5. TOOL DISPATCHER (called by agent.py for every tool call qwen3 makes)
# ==================================================================================
def tool_update_news_csv(args: dict, ctx: ToolContext) -> dict:
    """Validate qwen3's arguments, then call write_row(). Never raises: errors are returned as data."""
    try:
        article_id = int(args.get("article_id"))  # model may send "2" instead of 2
    except (TypeError, ValueError):
        return {"status": "error", "message": "article_id must be an integer"}
    article = ctx.articles_by_id.get(article_id)  # find the real article (url, source, hash)
    if article is None:
        return {"status": "error", "message": f"unknown article_id {article_id}"}
    summary = _clean_cell(args.get("summary", ""))  # model-written summary
    if len(summary) < 10:  # empty / useless summary
        return {"status": "error", "message": "summary is missing or too short"}
    headline = str(args.get("headline") or article.title)  # fall back to scraped headline
    entities = _as_entity_list(args.get("entities_mentioned"))  # list or string -> clean list
    return write_row(article, headline, summary, entities, ctx.sentiment_store, processed_by="qwen3")


TOOL_REGISTRY = {"update_news_csv": tool_update_news_csv}  # tool name -> python function


def execute_tool_call(name: str, args: dict, ctx: ToolContext) -> dict:
    """Run one tool call by name with full error protection."""
    func = TOOL_REGISTRY.get(name)  # look the tool up
    if func is None:  # model invented a tool name
        return {"status": "error", "message": f"unknown tool '{name}'. Use update_news_csv."}
    try:
        return func(args, ctx)  # run it
    except Exception as exc:  # e.g. CSV locked by Excel (PermissionError)
        log.exception("Tool %s crashed", name)
        return {"status": "error", "message": f"tool crashed: {exc}"}
