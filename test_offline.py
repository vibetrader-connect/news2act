"""test_offline.py -- verifies the pipeline LOGIC with fakes (no Ollama, no torch, no internet).

Run:  uv run python test_offline.py
Each check prints PASS/FAIL. If everything passes, any remaining problem is in your environment
(Ollama not running, model not pulled, website blocking) and not in the code logic.
"""
import json  # to build fake tool arguments
import tempfile  # throw-away folder so tests never touch your real CSV
from datetime import datetime, timedelta  # build fresh/old timestamps
from pathlib import Path  # path handling
from types import SimpleNamespace  # quick fake objects

import pandas as pd  # to inspect the CSV

import config  # settings (we redirect the paths below)

_tmp = Path(tempfile.mkdtemp())  # temp folder
config.DATA_DIR, config.LOG_DIR = _tmp / "data", _tmp / "logs"  # redirect output folders
config.CSV_PATH, config.LOG_PATH = config.DATA_DIR / "t.csv", config.LOG_DIR / "t.log"  # redirect files
config.LLM_RETRY_BACKOFF_S = 0  # no waiting in tests
config.POLITE_DELAY_S = 0  # no waiting in tests

import agent, scraper, sentiment, tools  # noqa: E402 (imported after config is redirected)
from logger_setup import setup_logging  # noqa: E402

setup_logging()  # write logs into the temp folder
RESULTS = []  # (name, ok)


def check(name: str, condition: bool) -> None:
    """Record and print one check."""
    RESULTS.append((name, bool(condition)))
    print(("PASS " if condition else "FAIL ") + name)


def make_article(i: int, title: str, hours_ago: float = 1.0) -> scraper.Article:
    """Build a fake Article."""
    pub = datetime.now(config.IST) - timedelta(hours=hours_ago)  # publish time
    return scraper.Article(title=title, url=f"https://ex.com/{i}", source="Test", query_or_source="q1", published=pub,
                           text=f"{title}. More detail follows here for article {i}.", article_hash=scraper.make_article_hash(title),
                           article_id=i)


def fake_response(content="", calls=None):
    """Build a fake Ollama response (native tool calls optional)."""
    tcs = [SimpleNamespace(function=SimpleNamespace(name=n, arguments=a)) for n, a in (calls or [])]  # tool calls
    return SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tcs), eval_count=50, eval_duration=5_000_000_000,
                           prompt_eval_count=300, load_duration=1_000_000_000)


class FakeClient:
    """Plays back scripted responses, one per chat() call."""

    def __init__(self, script): self.script, self.calls = list(script), 0  # scripted replies + call counter
    def show(self, model): return {"model": model}  # preflight succeeds
    def chat(self, **kwargs):
        self.calls += 1  # count calls
        return self.script.pop(0) if self.script else fake_response("")  # next reply or an empty one


def args_for(a: scraper.Article) -> dict:
    """Valid tool arguments for an article."""
    return {"article_id": a.article_id, "headline": a.title, "summary": f"Summary of {a.title} with numbers 5%.",
            "entities_mentioned": ["TCS", "Nifty IT"]}


# ---------------------------------------------------------------- 1. scraper
RSS = """<?xml version="1.0"?><rss><channel>
<item><title>Gold hits record high - Reuters</title><link>https://n.google/1</link><description>&lt;a&gt;Gold hits record high&lt;/a&gt;</description>
<pubDate>{fresh}</pubDate><source>Reuters</source></item>
<item><title>Old story from last week</title><link>https://n.google/2</link><description>old</description><pubDate>Mon, 01 Jan 2024 10:00:00 +0530</pubDate></item>
<item><title>TCS wins big deal in Europe</title><link>https://et.com/3</link><description>&lt;p&gt;TCS announced a large deal worth $1 billion.&lt;/p&gt;</description><pubDate>{fresh}</pubDate></item>
</channel></rss>""".format(fresh=(datetime.now(config.IST) - timedelta(hours=2)).strftime("%a, %d %b %Y %H:%M:%S %z"))
items = scraper.parse_feed(RSS, "Google News", "gold latest news", is_gnews=True)
check("parse_feed finds 3 items", len(items) == 3)
check("gnews ' - Reuters' suffix removed", items[0].title == "Gold hits record high")
check("source taken from <source>", items[0].source == "Reuters")
check("HTML stripped from description", "<p>" not in items[2].text and "$1 billion" in items[2].text)
fresh = [a for a in items if scraper.is_fresh(a, 24)]
check("freshness filter drops the 2024 story", len(fresh) == 2)
dup = scraper.dedupe_articles(fresh + [make_article(9, "Gold hits record high!")], known_hashes=set())
check("dedupe removes same headline with different punctuation", len(dup) == 2)
check("dedupe skips hashes already in CSV", len(scraper.dedupe_articles(fresh, {fresh[0].article_hash})) == 1)
check("near-duplicate headline removed", len(scraper.dedupe_articles([make_article(1, "Sensex jumps 500 points on strong global cues"),
                                                                       make_article(2, "Sensex jumps 500 points on strong global cues today")], set())) == 1)
check("parse_date handles ISO + RFC822", scraper.parse_date("2026-11-28T10:00:00Z") and scraper.parse_date("Sat, 28 Nov 2026 10:00:00 +0530"))
check("balance_by_label caps and round-robins", len(scraper.balance_by_label([make_article(i, f"Headline number {i} unique words {i*7}") for i in range(10)], 4)) == 4)

# ---------------------------------------------------------------- 2. tools / CSV
store = sentiment.SentimentStore()
arts = [make_article(i, f"Company {i} reports quarterly profit growth of {i*10} percent") for i in range(1, 7)]
ctx = tools.ToolContext({a.article_id: a for a in arts}, store)
r1 = tools.execute_tool_call("update_news_csv", args_for(arts[0]), ctx)
check("tool inserts a row", r1["status"] == "inserted")
r2 = tools.execute_tool_call("update_news_csv", args_for(arts[0]), ctx)
check("same article again -> updated, not duplicated", r2["status"] == "updated" and r2["rows_in_csv"] == 1)
check("bad article_id returns error (no crash)", tools.execute_tool_call("update_news_csv", {"article_id": 99, "summary": "x" * 20}, ctx)["status"] == "error")
check("unknown tool returns error", tools.execute_tool_call("rm_rf", {}, ctx)["status"] == "error")
check("string entities accepted", tools.execute_tool_call("update_news_csv", {**args_for(arts[1]), "entities_mentioned": "TCS, Infosys; Wipro"}, ctx)["status"] == "inserted")
df = pd.read_csv(config.CSV_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
check("CSV has all required columns", all(c in df.columns for c in ["timestamp", "query_or_source", "headline", "summary", "entities_mentioned", "sentiment_label", "sentiment_score"]))
check("new rows are Pending before FinBERT", set(df["sentiment_label"]) == {"Pending"})
store.put(arts[0].article_hash, {"label": "Positive", "score": 0.91, "confidence": 0.95, "probs": {}})
check("sync fills sentiment", tools.sync_sentiment_to_csv(store) == 1)
df = pd.read_csv(config.CSV_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
check("synced row has label+score", df.loc[df.article_hash == arts[0].article_hash, "sentiment_label"].iloc[0] == "Positive")
check("load_known_hashes sees stored rows", arts[0].article_hash in tools.load_known_hashes())

# ---------------------------------------------------------------- 3. agent safety nets
check("repairs trailing-comma JSON", agent.safe_json_loads('{"a": 1,}') == {"a": 1})
check("repairs ```json fences", agent.safe_json_loads('```json\n{"a": 2}\n```') == {"a": 2})
txt = '<tool_call>\n{"name": "update_news_csv", "arguments": {"article_id": 3, "summary": "abc defgh ijk", "headline": "h", "entities_mentioned": ["A"],}}\n</tool_call>'
check("extracts <tool_call> text with bad JSON", agent.extract_tool_calls_from_text(txt)[0][1]["article_id"] == 3)
check("extracts bare JSON arguments", agent.extract_tool_calls_from_text('Sure: {"article_id": 4, "summary": "long enough text", "headline": "h", "entities_mentioned": []}')[0][0] == "update_news_csv")

batch = arts[2:5]  # articles 3,4,5
# 3a native tool calls for all 3 -> exactly one LLM call
c = FakeClient([fake_response(calls=[("update_news_csv", args_for(a)) for a in batch])])
res = agent.process_batch(c, batch, ctx, 1)
check("native tool calls: 3 rows by qwen3, 1 LLM call", res == {"llm": 3, "fallback": 0} and c.calls == 1)
# 3b malformed text output for one article -> parsed from text
arts2 = [make_article(i, f"Another company {i} announces dividend of Rs {i} per share") for i in range(11, 13)]
ctx.articles_by_id.update({a.article_id: a for a in arts2})
bad = "<tool_call>\n" + json.dumps({"name": "update_news_csv", "arguments": args_for(arts2[0])})[:-2] + ",}}\n</tool_call>"
c = FakeClient([fake_response(content=bad), fake_response(calls=[("update_news_csv", args_for(arts2[1]))])])
res = agent.process_batch(c, arts2, ctx, 2)
check("malformed JSON repaired and saved", res["llm"] == 2 and res["fallback"] == 0)
# 3c model returns nothing useful -> retries -> fallback writes all rows
arts3 = [make_article(i, f"Silent model case {i}. Reliance Industries signs power deal with Adani Group") for i in range(21, 23)]
ctx.articles_by_id.update({a.article_id: a for a in arts3})
c = FakeClient([fake_response("I cannot help with that."), fake_response(""), fake_response("")])
res = agent.process_batch(c, arts3, ctx, 3)
check("garbage output -> extractive fallback for all", res == {"llm": 0, "fallback": 2} and c.calls == 3)
df = pd.read_csv(config.CSV_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
check("fallback rows flagged processed_by=fallback", (df["processed_by"] == "fallback").sum() == 2)
check("no duplicate hashes in CSV", df["article_hash"].is_unique)

# ---------------------------------------------------------------- 4. FinBERT job (fake analyzer) + parallel main flow
class FakeAnalyzer(sentiment.FinBertAnalyzer):
    """Skips torch: pretends every headline with 'profit' is positive."""
    def __init__(self): super().__init__(); self.model = object()  # non-None => run_finbert_job will not call load()
    def predict(self, texts): return [{"label": "Positive" if "profit" in t else "Neutral", "score": 0.5, "confidence": 0.8, "probs": {}} for t in texts]
    def unload(self): pass

s2 = sentiment.SentimentStore()
n = sentiment.run_finbert_job(arts, s2, FakeAnalyzer())
check("FinBERT job scores every article into the store", n == len(arts) and len(s2) == len(arts))

# full main() flow with everything faked
import main  # noqa: E402
config.CSV_PATH = config.DATA_DIR / "main_flow.csv"  # fresh CSV for this flow
flow_articles = [make_article(i, f"Main flow story {i} about profit at company {i} and gold prices") for i in range(1, 5)]
main.scraper.scrape_all = lambda *a, **k: flow_articles  # skip the network
main.sentiment.FinBertAnalyzer = FakeAnalyzer  # skip torch
agent.ollama.Client = lambda **k: FakeClient([fake_response(calls=[("update_news_csv", args_for(a)) for a in flow_articles[:3]]),
                                              fake_response(calls=[("update_news_csv", args_for(flow_articles[3]))])])
import sys  # to fake the command line
sys.argv = ["main.py", "-q", "gold"]  # simulate: uv run main.py -q gold
check("main() exits 0", main.main() == 0)
final = pd.read_csv(config.CSV_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
check("main flow wrote 4 rows", len(final) == 4)
check("every row has FinBERT sentiment (no Pending left)", (final["sentiment_label"] != "Pending").all() and (final["sentiment_label"] != "").all())
check("log file written", config.LOG_PATH.exists() and config.LOG_PATH.stat().st_size > 0)

failed = [n for n, ok in RESULTS if not ok]  # collect failures
print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
raise SystemExit(1 if failed else 0)  # non-zero exit if anything failed
