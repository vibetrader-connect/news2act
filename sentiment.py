"""sentiment.py -- local FinBERT (ProsusAI/finbert) sentiment scoring on CPU.

main.py starts run_finbert_job() in a background thread, so FinBERT scores the raw
article text WHILE qwen3 is still summarising. Results go into a SentimentStore (a
thread-safe dictionary keyed by article_hash); tools.py later copies them into the CSV.
"""
from __future__ import annotations  # modern type-hint syntax

import os  # to set an environment variable before loading the tokenizer
import threading  # Lock = protects the shared dictionary
import time  # timers for batch latency

import config  # settings (model name, batch size, threads)
from logger_setup import get_logger, log_event  # logging helpers

log = get_logger("sentiment")  # logger name: finagent.sentiment


# ==================================================================================
# 1. THREAD-SAFE RESULT STORE
# ==================================================================================
class SentimentStore:
    """Shared dictionary: article_hash -> {label, score, confidence, probs}."""

    def __init__(self) -> None:
        self._data: dict[str, dict] = {}  # the actual results
        self._lock = threading.Lock()  # only one thread may touch _data at a time

    def put(self, article_hash: str, result: dict) -> None:
        """Save one article's sentiment result."""
        with self._lock:  # acquire lock (released automatically)
            self._data[article_hash] = result

    def get(self, article_hash: str) -> dict | None:
        """Return the stored result or None if FinBERT has not scored it yet."""
        with self._lock:
            return self._data.get(article_hash)

    def __len__(self) -> int:
        """Number of scored articles."""
        with self._lock:
            return len(self._data)


# ==================================================================================
# 2. FINBERT WRAPPER
# ==================================================================================
class FinBertAnalyzer:
    """Loads ProsusAI/finbert once and scores lists of texts in small batches."""

    def __init__(self) -> None:
        self.tokenizer = None  # turns text into token ids
        self.model = None  # the neural network
        self.id2label: dict[int, str] = {}  # e.g. {0: 'positive', 1: 'negative', 2: 'neutral'}

    def load(self) -> None:
        """Download (first run only) and load the model into RAM (~0.5 GB)."""
        t0 = time.perf_counter()  # start timer
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # avoid tokenizer thread warnings
        import torch  # imported here so other modules start fast
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # HuggingFace classes

        torch.set_num_threads(config.TORCH_NUM_THREADS)  # leave CPU cores free for Ollama
        self.tokenizer = AutoTokenizer.from_pretrained(config.FINBERT_MODEL)  # load tokenizer
        self.model = AutoModelForSequenceClassification.from_pretrained(config.FINBERT_MODEL)  # load weights
        self.model.eval()  # inference mode (turns off dropout)
        self.id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}  # label names
        log_event(log, "finbert_loaded", model=config.FINBERT_MODEL, labels=self.id2label,
                  threads=config.TORCH_NUM_THREADS, seconds=round(time.perf_counter() - t0, 2))

    def predict(self, texts: list[str]) -> list[dict]:
        """Score texts. Returns one dict per text: label, score, confidence, probs."""
        import torch  # needed for softmax / no_grad

        results: list[dict] = []  # output list (same order as `texts`)
        for start in range(0, len(texts), config.FINBERT_BATCH_SIZE):  # walk through in batches
            batch = texts[start:start + config.FINBERT_BATCH_SIZE]  # slice of texts
            t0 = time.perf_counter()  # batch timer
            encoded = self.tokenizer(batch, padding=True, truncation=True,  # pad to equal length, cut long text
                                     max_length=config.FINBERT_MAX_LENGTH, return_tensors="pt")
            with torch.inference_mode():  # no gradient tracking = less RAM and faster
                logits = self.model(**encoded).logits  # raw scores, shape (batch, 3)
            probs = torch.softmax(logits, dim=-1).tolist()  # convert scores to probabilities
            for row in probs:  # one probability list per text
                by_label = {self.id2label[i]: float(p) for i, p in enumerate(row)}  # {'positive': 0.9, ...}
                best = max(by_label, key=by_label.get)  # label with the highest probability
                results.append({
                    "label": best.capitalize(),  # 'Positive' / 'Negative' / 'Neutral'
                    "score": round(by_label.get("positive", 0.0) - by_label.get("negative", 0.0), 4),  # signed -1..+1
                    "confidence": round(by_label[best], 4),  # probability of the winning label
                    "probs": {k: round(v, 4) for k, v in by_label.items()},  # all three probabilities
                })
            log_event(log, "finbert_batch", batch_size=len(batch), batch_index=start // config.FINBERT_BATCH_SIZE + 1,
                      seconds=round(time.perf_counter() - t0, 3))
        return results

    def unload(self) -> None:
        """Free RAM after scoring (important on an 8 GB machine)."""
        self.model, self.tokenizer = None, None  # drop references
        import gc  # garbage collector
        gc.collect()  # release memory now


# ==================================================================================
# 3. BACKGROUND JOB (called by main.py inside a ThreadPoolExecutor)
# ==================================================================================
def run_finbert_job(articles, store: SentimentStore, analyzer: FinBertAnalyzer | None = None) -> int:
    """Score every article's headline + snippet and put results into `store`. Returns count scored."""
    started = time.perf_counter()  # total timer
    analyzer = analyzer or FinBertAnalyzer()  # allow tests to inject a fake analyzer
    if analyzer.model is None:  # not loaded yet (a test double can set .model to skip loading)
        analyzer.load()  # download (first run) + load the model
    texts = [f"{a.title}. {a.text}" if a.text != a.title else a.title for a in articles]  # raw text per article
    log_event(log, "finbert_job_start", articles=len(texts))
    results = analyzer.predict(texts)  # score everything
    for art, res in zip(articles, results):  # pair each article with its result
        store.put(art.article_hash, res)  # save under the headline hash
        log_event(log, "finbert_result", article_id=art.article_id, headline=art.title[:90],
                  label=res["label"], score=res["score"], confidence=res["confidence"], probs=res["probs"])
    analyzer.unload()  # free memory for Ollama
    log_event(log, "finbert_job_end", scored=len(results), seconds=round(time.perf_counter() - started, 2))
    return len(results)
