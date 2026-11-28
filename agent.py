"""agent.py -- the agentic loop: qwen3:4b-instruct reads news and calls update_news_csv.

For every batch of articles:
    LLM call -> tool call(s) -> tool result sent back -> (repeat up to AGENT_MAX_STEPS)
Safety nets, in order:
    1. native tool_calls from Ollama
    2. tool call written as text (<tool_call>{...}</tool_call> or bare JSON) -> repaired + parsed
    3. corrective retry message ("call the tool now")
    4. extractive fallback (no LLM) so no article is ever lost
"""
from __future__ import annotations  # modern type hints

import json  # parse / build JSON
import re  # regex for tool-call text and entity guessing
import time  # timers and sleeps

import ollama  # official Ollama Python client

import config  # settings
import tools  # TOOL_SCHEMAS, execute_tool_call, write_row
from logger_setup import get_logger, log_event  # logging helpers
from scraper import Article  # Article dataclass

log = get_logger("agent")  # logger name: finagent.agent

SYSTEM_PROMPT = (  # fixed instructions for the model
    "You are a financial news analyst for Indian and global markets (NSE, BSE, commodities, FX). "
    "You will receive numbered news articles. For EACH article call the tool update_news_csv exactly once "
    "with: article_id (the number in brackets), a clean headline, a factual summary of at most 40 words "
    "(include figures, companies and the key event), and entities_mentioned (companies, tickers, commodities, "
    "indices, regulators). Do not invent facts that are not in the text. Do not give sentiment or opinions. "
    "Reply with tool calls only."
)
THINK_RE = re.compile(r"<think>.*?</think>", re.S)  # removes <think>...</think> blocks some Qwen builds emit
TOOL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)  # Qwen's text format for tool calls
STOPWORDS = {"The", "A", "An", "In", "On", "At", "For", "And", "But", "With", "From", "As", "By", "Of", "To",
             "Is", "Are", "Was", "Were", "It", "Its", "This", "That", "After", "Over", "Amid", "Says", "Said"}


# ==================================================================================
# 1. PARSING / REPAIR HELPERS (for malformed qwen3 output)
# ==================================================================================
def safe_json_loads(text: str):
    """json.loads with light repair (code fences, trailing commas, single quotes). None if hopeless."""
    if not isinstance(text, str):  # already parsed or None
        return text
    candidate = text.strip()  # remove outer whitespace
    candidate = re.sub(r"^```(?:json)?|```$", "", candidate, flags=re.M).strip()  # strip ``` fences
    for attempt in (candidate,  # 1) as-is
                    re.sub(r",\s*([}\]])", r"\1", candidate),  # 2) remove trailing commas
                    re.sub(r",\s*([}\]])", r"\1", candidate).replace("'", '"')):  # 3) single -> double quotes
        try:
            return json.loads(attempt)  # success
        except json.JSONDecodeError:
            continue  # try the next repair
    return None  # could not repair


def _find_json_blobs(text: str) -> list[str]:
    """Scan free text for valid JSON objects/arrays (used when the model forgets <tool_call> tags)."""
    decoder, blobs, idx = json.JSONDecoder(), [], 0  # decoder + results + cursor
    while idx < len(text):
        if text[idx] in "{[":  # possible JSON start
            try:
                obj, end = decoder.raw_decode(text[idx:])  # decode one JSON value
                blobs.append(json.dumps(obj))  # keep it
                idx += end  # jump past it
                continue
            except json.JSONDecodeError:
                pass  # not JSON here
        idx += 1  # move one character
    return blobs


def extract_tool_calls_from_text(text: str) -> list[tuple[str, dict]]:
    """Recover tool calls from plain text. Returns [(tool_name, args_dict), ...]."""
    text = THINK_RE.sub("", text or "")  # drop reasoning blocks
    blobs = TOOL_TAG_RE.findall(text) or _find_json_blobs(text)  # prefer <tool_call> tags, else bare JSON
    calls: list[tuple[str, dict]] = []  # result
    for blob in blobs:
        obj = safe_json_loads(blob)  # parse (with repair)
        for item in (obj if isinstance(obj, list) else [obj]):  # a blob may hold one call or a list
            if not isinstance(item, dict):
                continue
            if "name" in item:  # standard shape {"name": ..., "arguments": {...}}
                args = item.get("arguments", item.get("parameters", {}))
                args = safe_json_loads(args) if isinstance(args, str) else args  # arguments may be a JSON string
                if isinstance(args, dict):
                    calls.append((str(item["name"]), args))
            elif "article_id" in item and "summary" in item:  # model sent bare arguments only
                calls.append(("update_news_csv", item))
    return calls


def guess_entities(text: str) -> list[str]:
    """Cheap rule-based entity guess for the fallback path: ALL-CAPS tickers + Capitalised names."""
    found = re.findall(r"\b[A-Z]{2,6}\b|\b[A-Z][a-z]+(?:\s+[A-Z][a-z&]+)*\b", text)  # tickers and proper names
    out, seen = [], set()
    for name in found:
        if name in STOPWORDS or name.lower() in seen:  # skip common words / repeats
            continue
        seen.add(name.lower())
        out.append(name)
    return out[:6]  # keep it short


# ==================================================================================
# 2. LLM CALL WITH RETRIES + METRICS
# ==================================================================================
def call_llm(client: ollama.Client, messages: list, batch_no: int, step: int):
    """One chat() call with retry/backoff. Returns the response or None after all retries fail."""
    for attempt in range(1, config.LLM_MAX_RETRIES + 2):  # first try + retries
        t0 = time.perf_counter()  # latency timer
        try:
            response = client.chat(  # the actual Ollama request
                model=config.LLM_MODEL,
                messages=messages,
                tools=tools.TOOL_SCHEMAS,  # enables tool calling
                options=config.LLM_OPTIONS,  # CPU-only, temperature 0, context size...
                keep_alive=config.LLM_KEEP_ALIVE,  # keep model loaded between calls
            )
        except Exception as exc:  # network error, timeout, server error (kept broad: one batch must not kill the run)
            log_event(log, "llm_error", level=40, batch=batch_no, step=step, attempt=attempt, error=repr(exc))
            time.sleep(config.LLM_RETRY_BACKOFF_S * attempt)  # back off before retrying
            continue
        wall = time.perf_counter() - t0  # total seconds for this call
        out_tokens = getattr(response, "eval_count", 0) or 0  # generated tokens
        eval_s = (getattr(response, "eval_duration", 0) or 0) / 1e9  # generation time in seconds
        log_event(log, "llm_metrics", batch=batch_no, step=step, attempt=attempt,
                  prompt_tokens=getattr(response, "prompt_eval_count", 0) or 0, output_tokens=out_tokens,
                  tokens_per_sec=round(out_tokens / eval_s, 2) if eval_s else 0.0,
                  load_s=round((getattr(response, "load_duration", 0) or 0) / 1e9, 2), wall_s=round(wall, 2))
        return response
    return None  # all attempts failed


# ==================================================================================
# 3. ONE BATCH = ONE MINI AGENT LOOP
# ==================================================================================
def build_user_prompt(batch: list[Article]) -> str:
    """Format the batch as numbered articles."""
    parts = ["Process these articles. Call update_news_csv once per article.\n"]  # instruction line
    for art in batch:
        when = art.published.strftime("%Y-%m-%d %H:%M IST") if art.published else "unknown"  # publish time
        parts.append(f"[{art.article_id}] SOURCE: {art.source} | PUBLISHED: {when}\n"
                     f"HEADLINE: {art.title}\nTEXT: {art.text}\n")
    return "\n".join(parts)


def fallback_write(article: Article, ctx: tools.ToolContext, reason: str) -> None:
    """No-LLM path: first two sentences as summary + rule-based entities, written through the same writer."""
    sentences = re.split(r"(?<=[.!?])\s+", article.text)  # naive sentence split
    summary = " ".join(sentences[:2])[:300] or article.title  # extractive summary
    entities = guess_entities(f"{article.title}. {article.text}")  # rough entities
    log_event(log, "fallback_used", level=30, article_id=article.article_id, reason=reason)
    tools.write_row(article, article.title, summary, entities, ctx.sentiment_store, processed_by="fallback")


def process_batch(client: ollama.Client, batch: list[Article], ctx: tools.ToolContext, batch_no: int) -> dict:
    """Run the tool-calling loop for one batch. Returns counts of llm vs fallback rows."""
    expected = {a.article_id for a in batch}  # IDs that must be saved
    handled: set[int] = set()  # IDs saved successfully
    messages: list = [{"role": "system", "content": SYSTEM_PROMPT},  # conversation history
                      {"role": "user", "content": build_user_prompt(batch)}]
    retries_left = config.LLM_MAX_RETRIES  # corrective retries allowed
    log_event(log, "batch_start", batch=batch_no, article_ids=sorted(expected))

    for step in range(1, config.AGENT_MAX_STEPS + 1):  # agent loop
        response = call_llm(client, messages, batch_no, step)  # ask the model
        if response is None:  # LLM unreachable after retries
            break  # leave the loop; fallback handles the rest
        message = response.message  # assistant message object
        content = THINK_RE.sub("", message.content or "").strip()  # plain-text part of the reply
        if content:  # the model "thought out loud"
            log_event(log, "llm_reasoning", batch=batch_no, step=step, content=content[:500])

        calls: list[tuple[str, dict]] = []  # tool calls to run: [(name, args)]
        for tc in (message.tool_calls or []):  # 1) native tool calls
            args = tc.function.arguments  # usually a dict already
            args = safe_json_loads(args) if isinstance(args, str) else dict(args or {})  # parse if it is a string
            if isinstance(args, dict):
                calls.append((tc.function.name, args))
        origin = "native"  # where the calls came from (for the log)
        if not calls and content:  # 2) model wrote the call as text
            calls = extract_tool_calls_from_text(content)
            origin = "text_parsed"

        if not calls:  # 3) nothing usable
            log_event(log, "no_tool_call", level=30, batch=batch_no, step=step, retries_left=retries_left)
            if retries_left <= 0:  # out of retries
                break
            retries_left -= 1  # use one retry
            messages.append({"role": "assistant", "content": content or "(no output)"})  # keep history valid
            messages.append({"role": "user", "content": (  # nudge the model
                "That was not a valid tool call. Call update_news_csv now for article ids "
                f"{sorted(expected - handled)}. Output only tool calls with valid JSON.")})
            continue

        messages.append(message if origin == "native" else {"role": "assistant", "content": content})  # history
        for name, args in calls:  # execute each call
            t0 = time.perf_counter()
            result = tools.execute_tool_call(name, args, ctx)  # run the tool
            log_event(log, "tool_call", batch=batch_no, step=step, origin=origin, tool=name,
                      arguments=args, status=result.get("status"), output=result,
                      seconds=round(time.perf_counter() - t0, 3))
            if result.get("status") in ("inserted", "updated"):  # success
                handled.add(int(result["article_id"]))
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})  # feed result back
        if expected <= handled:  # everything saved -> skip the extra "wrap-up" LLM call (saves CPU time)
            break

    llm_count = len(handled & expected)  # saved by the model
    for art in batch:  # 4) fallback for anything the model missed
        if art.article_id not in handled:
            fallback_write(art, ctx, reason="model did not produce a valid tool call")
    log_event(log, "batch_end", batch=batch_no, llm_rows=llm_count, fallback_rows=len(expected) - llm_count)
    return {"llm": llm_count, "fallback": len(expected) - llm_count}


# ==================================================================================
# 4. PUBLIC ENTRY POINT
# ==================================================================================
def run_agent(articles: list[Article], ctx: tools.ToolContext) -> dict:
    """Process all articles in small batches. Falls back to extractive mode if Ollama is unavailable."""
    stats = {"llm": 0, "fallback": 0}  # totals
    started = time.perf_counter()  # total timer
    client = ollama.Client(host=config.OLLAMA_HOST, timeout=config.LLM_TIMEOUT_S)  # local server client
    try:
        client.show(config.LLM_MODEL)  # preflight: does the server know this model?
        llm_ready = True
    except Exception as exc:  # server down or model not pulled
        llm_ready = False
        log_event(log, "ollama_unavailable", level=40, error=repr(exc),
                  fix=f"start Ollama and run: ollama pull {config.LLM_MODEL}")
    for batch_no, start in enumerate(range(0, len(articles), config.AGENT_BATCH_SIZE), start=1):  # batches
        batch = articles[start:start + config.AGENT_BATCH_SIZE]
        if llm_ready:
            result = process_batch(client, batch, ctx, batch_no)
        else:  # no LLM: everything goes through the fallback so FinBERT still gets rows to fill
            for art in batch:
                fallback_write(art, ctx, reason="ollama unavailable")
            result = {"llm": 0, "fallback": len(batch)}
        stats["llm"] += result["llm"]
        stats["fallback"] += result["fallback"]
    log_event(log, "agent_done", **stats, seconds=round(time.perf_counter() - started, 2))
    return stats
