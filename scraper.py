"""scraper.py -- fetch, clean, freshness-filter and de-duplicate financial news.

Flow (see scrape_all at the bottom):
    queries  -> Google News RSS  \
    static sources (rss/gnews/html) -> Article objects -> keep last 24h -> de-duplicate -> cap
Blocked pages never crash the run: HTTP -> (blocked?) -> Playwright Chromium -> skip + log.
"""
from __future__ import annotations  # lets us write `datetime | None` in type hints

import hashlib  # sha256 fingerprints for duplicate detection
import html  # unescape &amp; &nbsp; etc.
import json  # read JSON-LD blocks that hold publish dates
import re  # regular expressions for text cleaning
import time  # sleep() and timers
import warnings  # silence harmless BeautifulSoup warnings
from dataclasses import dataclass  # tidy container class for one article
from datetime import datetime, timedelta  # time maths for the 24h window
from email.utils import parsedate_to_datetime  # parses RSS dates like 'Sat, 28 Nov 2026 10:00:00 +0530'
from urllib.parse import quote_plus, urljoin, urlparse  # URL helpers

import httpx  # modern HTTP client (already installed as an ollama dependency)
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning  # HTML/XML parser

import config  # all settings
from logger_setup import get_logger, log_event  # logging helpers

warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)  # text that looks like a URL is fine
log = get_logger("scraper")  # logger name: finagent.scraper


# ==================================================================================
# 1. DATA CONTAINER
# ==================================================================================
@dataclass
class Article:
    """One news item moving through the pipeline."""

    title: str  # original scraped headline (used for the duplicate hash)
    url: str  # link to the article
    source: str  # publisher / feed name, e.g. 'Moneycontrol Latest'
    query_or_source: str  # the user query or static source label that found it
    published: datetime | None  # publish time (timezone-aware) or None if unknown
    text: str  # cleaned snippet/body (<= MAX_CHARS_PER_ARTICLE)
    article_hash: str = ""  # fingerprint of the headline (filled by make_article_hash)
    article_id: int = 0  # 1..N number shown to the LLM so it can refer to this article


# ==================================================================================
# 2. SMALL HELPERS (cleaning, hashing, dates)
# ==================================================================================
def normalize_headline(title: str) -> str:
    """lower-case, remove punctuation, collapse spaces -> stable text for hashing."""
    title = re.sub(r"[^a-z0-9 ]", " ", title.lower())  # keep only letters, digits, spaces
    return re.sub(r"\s+", " ", title).strip()  # collapse repeated spaces


def make_article_hash(title: str) -> str:
    """sha256 of the normalised headline, shortened to 16 hex characters."""
    return hashlib.sha256(normalize_headline(title).encode("utf-8")).hexdigest()[:16]  # 16 chars is plenty


def clean_text(raw: str, limit: int = config.MAX_CHARS_PER_ARTICLE) -> str:
    """Strip HTML tags/entities, collapse whitespace, trim to `limit` characters."""
    if not raw:  # None or empty string
        return ""  # nothing to clean
    text = BeautifulSoup(raw, "html.parser").get_text(" ")  # remove tags, keep text
    text = html.unescape(text)  # turn &amp; into & etc.
    text = re.sub(r"\s+", " ", text).strip()  # collapse newlines/tabs/multiple spaces
    return text[:limit]  # trim so prompts stay small


def parse_date(value: str | None) -> datetime | None:
    """Parse RSS (RFC 822) or ISO-8601 dates into timezone-aware datetimes; None if impossible."""
    if not value:  # missing date
        return None  # unknown
    value = value.strip()  # remove stray spaces
    parsed = None  # will hold the datetime
    try:  # first try RSS style, e.g. 'Sat, 28 Nov 2026 10:00:00 +0530'
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):  # not RSS style
        try:  # then try ISO style, e.g. '2026-11-28T10:00:00+05:30'
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:  # neither format worked
            return None  # give up: date unknown
    if parsed.tzinfo is None:  # naive time (no timezone info)
        parsed = parsed.replace(tzinfo=config.IST)  # assume Indian time
    return parsed.astimezone(config.IST)  # normalise everything to IST


def is_fresh(article: Article, hours: int) -> bool:
    """True if the article was published within the last `hours` hours."""
    if article.published is None:  # unknown publish time
        return config.KEEP_UNDATED  # keep or drop according to config
    cutoff = datetime.now(config.IST) - timedelta(hours=hours)  # oldest allowed time
    return article.published >= cutoff  # newer than cutoff -> fresh


def headline_similarity(a: str, b: str) -> float:
    """Jaccard word-overlap between two headlines (0 = different, 1 = identical)."""
    set_a, set_b = set(normalize_headline(a).split()), set(normalize_headline(b).split())  # word sets
    if not set_a or not set_b:  # one headline is empty
        return 0.0  # cannot be similar
    return len(set_a & set_b) / len(set_a | set_b)  # shared words / all words


# ==================================================================================
# 3. NETWORK LAYER (HTTP first, Playwright as the 'blocked page' fallback)
# ==================================================================================
class PlaywrightFetcher:
    """Lazy headless-Chromium wrapper. The browser only starts if a page blocks plain HTTP."""

    def __init__(self) -> None:
        self._pw = None  # Playwright driver handle
        self._browser = None  # Chromium browser handle

    def _start(self) -> bool:
        """Launch Chromium once. Returns False if Playwright/Chromium is not installed."""
        if self._browser is not None:  # already running
            return True
        try:  # import here so the project still runs when Playwright is missing
            from playwright.sync_api import sync_playwright  # noqa: WPS433 (deliberate lazy import)

            self._pw = sync_playwright().start()  # start the Playwright driver
            self._browser = self._pw.chromium.launch(headless=True)  # headless = no window
            log_event(log, "playwright_started")  # observability
            return True
        except Exception as exc:  # missing browser, sandbox limits, etc.
            log.error("Playwright could not start (%s). Run: uv run playwright install chromium", exc)
            return False

    def get(self, url: str, rendered: bool = True) -> str | None:
        """Load `url` in Chromium. rendered=True -> final DOM (JS executed); False -> raw body (RSS/XML)."""
        if not self._start():  # browser unavailable
            return None
        page = None  # defined up-front so `finally` is safe
        try:
            page = self._browser.new_page(user_agent=config.USER_AGENT)  # fresh tab
            page.route(  # skip images/fonts/media: faster and lighter on 8 GB RAM
                "**/*",
                lambda route: route.abort()
                if route.request.resource_type in {"image", "media", "font"}
                else route.continue_(),
            )
            response = page.goto(url, wait_until="domcontentloaded", timeout=config.PLAYWRIGHT_TIMEOUT_MS)  # load
            if rendered:  # JS-driven pages (NSE/BSE) need a moment to draw content
                page.wait_for_timeout(2500)  # wait 2.5 s for scripts
                return page.content()  # final HTML after JavaScript
            return response.text() if response else None  # raw body (good for RSS/XML)
        except Exception as exc:  # timeout, navigation error, anti-bot page
            log.warning("Playwright failed for %s: %s", url, exc)
            return None
        finally:
            if page is not None:  # always free the tab
                page.close()

    def close(self) -> None:
        """Shut Chromium down (frees ~300 MB RAM before the LLM starts)."""
        try:
            if self._browser:  # browser running?
                self._browser.close()  # close it
            if self._pw:  # driver running?
                self._pw.stop()  # stop it
        except Exception as exc:  # shutting down should never crash the run
            log.debug("Playwright close error: %s", exc)
        finally:
            self._browser, self._pw = None, None  # reset handles


def fetch_text(url: str, client: httpx.Client, fetcher: PlaywrightFetcher,
               rendered: bool = False, allow_browser: bool = True) -> str | None:
    """Download a URL. Retries on network errors; uses Playwright if blocked. Returns text or None."""
    blocked = False  # becomes True on 403/429/503 (typical anti-bot answers)
    for attempt in range(1, config.REQUEST_RETRIES + 2):  # first try + N retries
        try:
            resp = client.get(url)  # plain HTTP GET
            if resp.status_code == 200 and len(resp.text) > 200:  # success with real content
                return resp.text
            blocked = resp.status_code in (403, 429, 503) or len(resp.text) <= 200  # blocked or empty shell
            log_event(log, "http_non_200", level=30, url=url, status=resp.status_code, attempt=attempt)
            if resp.status_code in (404, 410):  # page is gone: no retry, no browser
                return None
            if blocked:  # retrying plain HTTP will not help
                break
        except httpx.HTTPError as exc:  # timeout, DNS, connection reset...
            log_event(log, "http_error", level=30, url=url, error=str(exc), attempt=attempt)
        time.sleep(config.RETRY_BACKOFF_S * attempt)  # wait a little longer each time
    if allow_browser and config.USE_PLAYWRIGHT_FALLBACK:  # last resort: real browser
        log_event(log, "playwright_fallback", url=url, blocked=blocked)
        return fetcher.get(url, rendered=rendered)
    return None  # nothing worked: caller will skip this source


# ==================================================================================
# 4. PARSERS (RSS feeds, HTML listing pages, article pages)
# ==================================================================================
def parse_feed(xml_text: str, source_name: str, label: str, is_gnews: bool) -> list[Article]:
    """Turn RSS XML into Article objects."""
    soup = BeautifulSoup(xml_text, "xml")  # 'xml' parser (needs lxml) keeps <link> tags intact
    articles: list[Article] = []  # result list
    for item in soup.find_all("item")[: config.MAX_ARTICLES_PER_SOURCE]:  # newest items first in most feeds
        title = clean_text(item.title.get_text() if item.title else "", 300)  # headline
        link = (item.link.get_text() if item.link else "").strip()  # article URL
        if not title or not link:  # unusable item
            continue
        pub_source = item.source.get_text().strip() if item.source else source_name  # real publisher (gnews)
        if is_gnews and pub_source and title.endswith(f" - {pub_source}"):  # Google appends ' - Publisher'
            title = title[: -len(f" - {pub_source}")].strip()  # remove it for clean headlines
        text = clean_text(item.description.get_text() if item.description else "")  # snippet
        if not text or headline_similarity(text, title) > 0.9:  # Google repeats the title as description
            text = title  # use the headline as the text
        articles.append(Article(
            title=title, url=link, source=pub_source or source_name, query_or_source=label,
            published=parse_date(item.pubDate.get_text() if item.pubDate else None),
            text=text, article_hash=make_article_hash(title),
        ))
    return articles


def parse_listing_page(html_text: str, base_url: str, source_name: str) -> list[tuple[str, str]]:
    """Find (headline, absolute_url) pairs on a normal HTML page. Best effort."""
    soup = BeautifulSoup(html_text, "html.parser")  # parse the page
    base_host = urlparse(base_url).netloc.split(":")[0].removeprefix("www.")  # e.g. 'nseindia.com'
    seen: set[str] = set()  # avoid the same link twice
    pairs: list[tuple[str, str]] = []  # result
    for a in soup.find_all("a", href=True):  # every link on the page
        text = re.sub(r"\s+", " ", a.get_text(" ")).strip()  # visible link text
        href = urljoin(base_url, a["href"])  # make absolute
        host = urlparse(href).netloc.removeprefix("www.")  # link's domain
        if len(text) < config.MIN_LINK_TEXT_CHARS or not href.startswith("http"):  # too short / not web
            continue
        if base_host not in host or href in seen:  # other site or already seen
            continue
        seen.add(href)  # remember it
        pairs.append((text, href))  # keep it
    return pairs[: config.MAX_ARTICLES_PER_SOURCE]  # cap


def parse_article_page(html_text: str) -> tuple[str, datetime | None]:
    """Extract (body_text, published_datetime) from an article page using meta tags / JSON-LD / <p>."""
    soup = BeautifulSoup(html_text, "html.parser")  # parse
    published = None  # will hold the date if found
    for prop in ("article:published_time", "og:published_time", "datePublished", "pubdate"):  # common meta names
        tag = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})  # try both
        if tag and tag.get("content"):  # found a value
            published = parse_date(tag["content"])
            if published:
                break  # first valid date wins
    if published is None:  # fall back to JSON-LD structured data
        for script in soup.find_all("script", type="application/ld+json"):  # each JSON-LD block
            try:
                data = json.loads(script.string or "{}")  # parse JSON
            except json.JSONDecodeError:  # malformed block
                continue
            for obj in (data if isinstance(data, list) else [data]):  # block can be a list
                if isinstance(obj, dict) and obj.get("datePublished"):  # has a date
                    published = parse_date(str(obj["datePublished"]))
                    break
            if published:
                break
    description = ""  # meta description = a good short summary
    meta = soup.find("meta", attrs={"name": "description"}) or soup.find("meta", attrs={"property": "og:description"})
    if meta and meta.get("content"):  # found one
        description = meta["content"]
    paragraphs = [p.get_text(" ") for p in soup.find_all("p")]  # all paragraphs
    body = " ".join(p for p in paragraphs if len(p) > 60)  # keep real sentences, drop menu crumbs
    return clean_text(f"{description} {body}"), published  # combined text + date


# ==================================================================================
# 5. SOURCE-LEVEL SCRAPERS
# ==================================================================================
def scrape_gnews(query: str, label: str, source_name: str, client: httpx.Client,
                 fetcher: PlaywrightFetcher) -> list[Article]:
    """Google News RSS search for `query` limited to the last day."""
    url = config.GNEWS_URL.format(q=quote_plus(f"{query} {config.GNEWS_TIME_FILTER}"))  # build search URL
    xml_text = fetch_text(url, client, fetcher, rendered=False)  # download the RSS
    if not xml_text:  # blocked or offline
        log_event(log, "source_failed", level=30, source=source_name, url=url)
        return []
    return parse_feed(xml_text, source_name, label, is_gnews=True)  # RSS -> Articles


def scrape_rss(source: dict, client: httpx.Client, fetcher: PlaywrightFetcher) -> list[Article]:
    """Scrape a normal RSS feed from STATIC_SOURCES."""
    xml_text = fetch_text(source["url"], client, fetcher, rendered=False)  # download feed
    if not xml_text:  # failed
        log_event(log, "source_failed", level=30, source=source["name"], url=source["url"])
        return []
    return parse_feed(xml_text, source["name"], source["name"], is_gnews=False)  # parse


def scrape_html(source: dict, client: httpx.Client, fetcher: PlaywrightFetcher) -> list[Article]:
    """Scrape a normal web page: find headline links, then open a few for date + body."""
    page_html = fetch_text(source["url"], client, fetcher, rendered=False)  # try cheap HTTP first
    pairs = parse_listing_page(page_html, source["url"], source["name"]) if page_html else []  # find links
    if len(pairs) < 3 and config.USE_PLAYWRIGHT_FALLBACK:  # page is probably JavaScript-rendered
        page_html = fetcher.get(source["url"], rendered=True)  # render it in Chromium
        pairs = parse_listing_page(page_html, source["url"], source["name"]) if page_html else []  # retry parse
    articles: list[Article] = []  # result
    for idx, (title, link) in enumerate(pairs):  # each headline link
        body, published = "", None  # defaults when we do not open the page
        if idx < config.HTML_DETAIL_FETCH_LIMIT:  # only open the first few (time budget)
            detail = fetch_text(link, client, fetcher, rendered=False, allow_browser=False)  # cheap fetch only
            if detail:
                body, published = parse_article_page(detail)  # body text + publish date
            time.sleep(config.POLITE_DELAY_S / 2)  # be polite
        articles.append(Article(
            title=clean_text(title, 300), url=link, source=source["name"], query_or_source=source["name"],
            published=published, text=body or clean_text(title), article_hash=make_article_hash(title),
        ))
    return articles


# ==================================================================================
# 6. DE-DUPLICATION AND BALANCING
# ==================================================================================
def dedupe_articles(articles: list[Article], known_hashes: set[str]) -> list[Article]:
    """Drop exact duplicates, near-duplicates, and anything already stored in the CSV."""
    kept: list[Article] = []  # survivors
    seen_hashes = set(known_hashes)  # hashes already in CSV + hashes kept so far
    seen_urls: set[str] = set()  # URLs kept so far
    for art in articles:  # in order received
        if art.article_hash in seen_hashes or art.url in seen_urls:  # exact duplicate
            continue
        if any(headline_similarity(art.title, k.title) >= config.SIMILARITY_THRESHOLD for k in kept):  # near-dup
            continue
        kept.append(art)  # new story
        seen_hashes.add(art.article_hash)  # remember hash
        seen_urls.add(art.url)  # remember URL
    return kept


def balance_by_label(articles: list[Article], cap: int) -> list[Article]:
    """Round-robin across queries/sources so one noisy source cannot use the whole cap."""
    groups: dict[str, list[Article]] = {}  # label -> its articles
    for art in articles:
        groups.setdefault(art.query_or_source, []).append(art)  # group by label
    for items in groups.values():  # newest first inside each group
        items.sort(key=lambda a: a.published or datetime.min.replace(tzinfo=config.IST), reverse=True)
    picked: list[Article] = []  # result
    while len(picked) < cap and any(groups.values()):  # until full or all groups empty
        for items in groups.values():  # one from each group per round
            if items and len(picked) < cap:
                picked.append(items.pop(0))
    return picked


# ==================================================================================
# 7. PUBLIC ENTRY POINT
# ==================================================================================
def scrape_all(queries: list[str], include_static: bool, hours: int, known_hashes: set[str]) -> list[Article]:
    """Run every query + static source, then clean, filter, de-duplicate and number the articles."""
    started = time.perf_counter()  # start timer
    log_event(log, "scrape_start", queries=queries, static_sources=len(config.STATIC_SOURCES) if include_static else 0,
              lookback_hours=hours)
    candidates: list[Article] = []  # everything scraped, before filtering
    per_source: dict[str, int] = {}  # label -> count (for the log)
    fetcher = PlaywrightFetcher()  # lazy: starts Chromium only if needed
    with httpx.Client(headers={"User-Agent": config.USER_AGENT}, timeout=config.REQUEST_TIMEOUT_S,
                      follow_redirects=True) as client:  # one shared HTTP session
        try:
            for query in queries:  # 1) dynamic user queries
                found = scrape_gnews(query, query, "Google News", client, fetcher)
                per_source[query] = len(found)
                log_event(log, "source_done", source=f"query:{query}", articles=len(found))
                candidates.extend(found)
                time.sleep(config.POLITE_DELAY_S)  # be polite
            if include_static:  # 2) static source list
                for src in config.STATIC_SOURCES:
                    t0 = time.perf_counter()  # per-source timer
                    if src["kind"] == "rss":
                        found = scrape_rss(src, client, fetcher)
                    elif src["kind"] == "gnews":
                        found = scrape_gnews(src["query"], src["name"], src["name"], client, fetcher)
                    else:  # "html"
                        found = scrape_html(src, client, fetcher)
                    per_source[src["name"]] = len(found)
                    log_event(log, "source_done", source=src["name"], url=src.get("url", src.get("query")),
                              articles=len(found), seconds=round(time.perf_counter() - t0, 2))
                    candidates.extend(found)
                    time.sleep(config.POLITE_DELAY_S)
        finally:
            fetcher.close()  # always free Chromium memory

    fresh = [a for a in candidates if is_fresh(a, hours)]  # keep last-24h (or undated, per config)
    undated = sum(1 for a in fresh if a.published is None)  # how many have no date
    unique = dedupe_articles(fresh, known_hashes)  # remove duplicates + already-stored items
    final = balance_by_label(unique, config.MAX_ARTICLES_PER_RUN)  # cap, spread across sources
    for number, art in enumerate(final, start=1):  # give each article an ID for the LLM
        art.article_id = number
    log_event(log, "scrape_end", scraped=len(candidates), fresh=len(fresh), undated=undated,
              after_dedupe=len(unique), sent_to_agent=len(final), per_source=per_source,
              seconds=round(time.perf_counter() - started, 2))
    return final
