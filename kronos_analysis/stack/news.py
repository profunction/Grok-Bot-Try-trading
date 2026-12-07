"""News, attention, and positioning features with a publication lag.

Only observations whose timestamp is on or before ``origin - lag`` are used.
Paid vendors are read from the environment and otherwise left empty.
"""

from __future__ import annotations

import os
import time
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "kronos-analysis/0.2 (research)", "Accept": "application/json"})

PAID_SOURCES = {
    "CRYPTOPANIC_API_KEY": "CryptoPanic news stream and vote counts. Historical news with community votes.",
    "SANTIMENT_API_KEY": "Santiment social volume and sentiment. Needs a paid plan for history.",
    "LUNARCRUSH_API_KEY": "LunarCrush social engagement and galaxy score.",
    "GLASSNODE_API_KEY": "Glassnode on-chain activity (exchange flows, active addresses).",
    "COINGLASS_API_KEY": "CoinGlass aggregated open interest and liquidations.",
    "CRYPTOCOMPARE_API_KEY": "CoinDesk/CryptoCompare news feed. The public news endpoint now rejects calls without a key.",
}

SENTIMENT_MODELS = {
    "finbert": "ProsusAI/finbert",
    "cryptobert": "kk08/CryptoBERT",
    "crypto-small": "freeweight/crypto-sentiment-small",
    # A small instruction model. Used only when the headline list is short enough for CPU.
    "tiny-llm": "Qwen/Qwen2.5-0.5B-Instruct",
}
TINY_LLM_MAX_HEADLINES = 80

# Decided before the stacked backtest: average the models that load.
# FinGPT sentiment checkpoints are 7B-13B and are not run on CPU.
PRIMARY_SENTIMENT = "average"


def available_paid_sources() -> dict[str, bool]:
    return {name: bool(os.environ.get(name)) for name in PAID_SOURCES}


def fetch_fear_greed() -> pd.DataFrame:
    payload = _SESSION.get("https://api.alternative.me/fng/?limit=0&format=json", timeout=30).json()
    rows = payload.get("data") or []
    frame = pd.DataFrame(
        {
            "published": pd.to_datetime([int(row["timestamp"]) for row in rows], unit="s", utc=True),
            "fear_greed": [float(row["value"]) for row in rows],
        }
    )
    return frame.sort_values("published").drop_duplicates("published").reset_index(drop=True)


def fetch_wikipedia_views(article: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    start_s = pd.Timestamp(start).tz_convert("UTC").strftime("%Y%m%d")
    end_s = pd.Timestamp(end).tz_convert("UTC").strftime("%Y%m%d")
    title = quote(article, safe="()_")
    url = (
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia/all-access/all-agents/{title}/daily/{start_s}/{end_s}"
    )
    payload = _SESSION.get(url, timeout=30).json()
    items = payload.get("items") or []
    if not items:
        return pd.DataFrame(columns=["published", "wiki_views"])
    published = pd.to_datetime([item["timestamp"] for item in items], format="%Y%m%d%H", utc=True)
    # A day's pageviews are published after that day closes.
    published = published + pd.Timedelta(days=1)
    return pd.DataFrame({"published": published, "wiki_views": [int(item["views"]) for item in items]})


def fetch_okx_series(path: str, inst_id: str, value_index: int = 1) -> pd.DataFrame:
    rows = []
    end = None
    for _page in range(12):
        params = {"instId": inst_id, "period": "1D"}
        if end is not None:
            params["end"] = str(end)
        response = _SESSION.get(f"https://www.okx.com{path}", params=params, timeout=20)
        payload = response.json()
        batch = payload.get("data") or []
        if not batch:
            break
        rows.extend(batch)
        oldest = min(int(item[0]) for item in batch)
        if end == oldest:
            break
        end = oldest
        if len(batch) < 10:
            break
    if not rows:
        return pd.DataFrame(columns=["published", "value"])
    frame = pd.DataFrame(
        {
            "published": pd.to_datetime([int(item[0]) for item in rows], unit="ms", utc=True),
            "value": [float(item[value_index]) for item in rows],
        }
    )
    # Daily buckets are treated as known at the end of that day.
    frame["published"] = frame["published"] + pd.Timedelta(days=1)
    return frame.sort_values("published").drop_duplicates("published").reset_index(drop=True)


def fetch_gdelt_headlines(query: str, start: pd.Timestamp, end: pd.Timestamp, max_calls: int = 8) -> pd.DataFrame:
    """A few GDELT artlist calls. The API allows about one request every 5 seconds."""
    start = pd.Timestamp(start).tz_convert("UTC")
    end = pd.Timestamp(end).tz_convert("UTC")
    span = end - start
    step = max(span / max_calls, pd.Timedelta(days=1))
    rows = []
    cursor = start
    calls = 0
    while cursor < end and calls < max_calls:
        nxt = min(cursor + step, end)
        params = {
            "query": query,
            "mode": "artlist",
            "maxrecords": 250,
            "format": "json",
            "startdatetime": cursor.strftime("%Y%m%d%H%M%S"),
            "enddatetime": nxt.strftime("%Y%m%d%H%M%S"),
        }
        if calls:
            time.sleep(5.5)
        try:
            response = _SESSION.get("https://api.gdeltproject.org/api/v2/doc/doc", params=params, timeout=30)
            calls += 1
        except requests.RequestException as exc:
            raise RuntimeError(f"GDELT request failed: {exc}") from exc
        if response.status_code == 429 or "limit requests" in response.text.lower():
            raise RuntimeError("GDELT DOC API rate limit (one request every 5 seconds, and this address is still limited)")
        if response.status_code != 200 or not response.text.strip().startswith("{"):
            raise RuntimeError(f"GDELT returned HTTP {response.status_code}")
        articles = response.json().get("articles") or []
        for article in articles:
            seen = article.get("seendate") or ""
            try:
                published = pd.to_datetime(seen, format="%Y%m%dT%H%M%SZ", utc=True)
            except (ValueError, TypeError):
                continue
            title = article.get("title") or ""
            if title:
                rows.append({"published": published, "title": title})
        cursor = nxt
    if not rows:
        return pd.DataFrame(columns=["published", "title"])
    return pd.DataFrame(rows).sort_values("published").drop_duplicates("title").reset_index(drop=True)


def fetch_hn_headlines(query: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Hacker News stories from the public Algolia API, one page per month.

    Each month keeps the 50 newest matching stories. That is a sample, not every post.
    """
    start = pd.Timestamp(start).tz_convert("UTC")
    end = pd.Timestamp(end).tz_convert("UTC")
    rows = []
    cursor = start
    while cursor < end:
        nxt = min(cursor + pd.Timedelta(days=31), end)
        params = {
            "query": query,
            "tags": "story",
            "hitsPerPage": 50,
            "numericFilters": f"created_at_i>{int(cursor.timestamp())},created_at_i<{int(nxt.timestamp())}",
        }
        response = _SESSION.get("https://hn.algolia.com/api/v1/search_by_date", params=params, timeout=30)
        response.raise_for_status()
        for hit in response.json().get("hits") or []:
            title = (hit.get("title") or "").strip()
            created = hit.get("created_at")
            if not title or not created:
                continue
            rows.append({"published": pd.to_datetime(created, utc=True), "title": title})
        cursor = nxt
        time.sleep(0.2)
    if not rows:
        return pd.DataFrame(columns=["published", "title"])
    return pd.DataFrame(rows).sort_values("published").drop_duplicates("title").reset_index(drop=True)


def fetch_rss_headlines(urls: list[str]) -> pd.DataFrame:
    """Latest RSS items for the live signal. Not a historical archive."""
    rows = []
    for url in urls:
        try:
            response = _SESSION.get(url, timeout=20)
            response.raise_for_status()
        except requests.RequestException:
            continue
        text = response.text
        chunks = text.split("<item")
        for chunk in chunks[1:]:
            title = _tag(chunk, "title")
            pub = _tag(chunk, "pubDate")
            if not title:
                continue
            published = pd.to_datetime(pub, utc=True, errors="coerce")
            if pd.isna(published):
                continue
            rows.append({"published": published, "title": title})
    if not rows:
        return pd.DataFrame(columns=["published", "title"])
    return pd.DataFrame(rows).sort_values("published").drop_duplicates("title").reset_index(drop=True)


def _tag(chunk: str, name: str) -> str:
    start = chunk.find(f"<{name}")
    if start < 0:
        return ""
    open_end = chunk.find(">", start)
    close = chunk.find(f"</{name}>", open_end)
    if open_end < 0 or close < 0:
        return ""
    value = chunk[open_end + 1 : close]
    return value.replace("<![CDATA[", "").replace("]]>", "").strip()


def signed_sentiment(label: str, score: float) -> float:
    name = label.strip().lower().replace("_", " ")
    if name in {"positive", "bullish", "label 1"}:
        return float(score)
    if name in {"negative", "bearish", "label 0"}:
        return -float(score)
    words = set(name.replace(",", " ").split())
    if "bullish" in words or "positive" in words:
        return float(score)
    if "bearish" in words or "negative" in words:
        return -float(score)
    return 0.0


class SentimentScorer:
    """CPU sentiment models, loaded one at a time.

    FinGPT's 7B and 13B checkpoints are not loaded. The tiny instruction model
    is skipped when there are too many headlines for a CPU pass.
    """

    def __init__(self, names: list[str] | None = None):
        self.names = names or list(SENTIMENT_MODELS)
        self.skipped = []

    def score(self, titles: list[str]) -> dict[str, np.ndarray]:
        output = {}
        for name in self.names:
            repo = SENTIMENT_MODELS.get(name, name)
            try:
                if name == "tiny-llm":
                    output[name] = _score_tiny_llm(repo, titles)
                else:
                    output[name] = _score_classifier(repo, titles)
            except Exception as exc:
                self.skipped.append({"name": name, "reason": str(exc)})
        return output


def _score_classifier(repo: str, titles: list[str]) -> np.ndarray:
    if not titles:
        return np.array([])
    from transformers import pipeline

    pipe = pipeline("text-classification", model=repo, tokenizer=repo, device=-1)
    try:
        rows = pipe(list(titles), batch_size=16, truncation=True, max_length=128)
    finally:
        del pipe
    return np.array([signed_sentiment(row["label"], row["score"]) for row in rows], dtype=float)


def _score_tiny_llm(repo: str, titles: list[str]) -> np.ndarray:
    if not titles:
        return np.array([])
    if len(titles) > TINY_LLM_MAX_HEADLINES:
        raise RuntimeError(f"{len(titles)} headlines exceeds the CPU limit of {TINY_LLM_MAX_HEADLINES}")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float32)
    model.eval()
    scores = []
    try:
        for title in titles:
            prompt = (
                "Classify this crypto headline as bullish, bearish, or neutral. "
                f"Reply with one word.\nHeadline: {title}\nAnswer:"
            )
            tokens = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
            with torch.no_grad():
                generated = model.generate(**tokens, max_new_tokens=2, do_sample=False)
            word = tokenizer.decode(generated[0, tokens["input_ids"].shape[1] :], skip_special_tokens=True)
            scores.append(signed_sentiment(word, 1.0))
    finally:
        del model
    return np.array(scores, dtype=float)


def asof_last(origin: pd.Timestamp, frame: pd.DataFrame, column: str, lag: pd.Timedelta) -> float:
    """Last published value at or before ``origin - lag``."""
    if frame is None or len(frame) == 0 or column not in frame.columns:
        return float("nan")
    cutoff = pd.Timestamp(origin).tz_convert("UTC") - lag
    eligible = frame.loc[frame["published"] <= cutoff].sort_values("published")
    if len(eligible) == 0 or column not in eligible.columns:
        return float("nan")
    return float(eligible[column].iloc[-1])


def headlines_before(origin: pd.Timestamp, headlines: pd.DataFrame, lookback: pd.Timedelta) -> pd.DataFrame:
    if headlines is None or len(headlines) == 0:
        return headlines.iloc[0:0] if headlines is not None else pd.DataFrame(columns=["published", "title"])
    cutoff = pd.Timestamp(origin).tz_convert("UTC")
    start = cutoff - lookback
    mask = (headlines["published"] <= cutoff) & (headlines["published"] > start)
    return headlines.loc[mask]


LIVE_RSS = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
]
