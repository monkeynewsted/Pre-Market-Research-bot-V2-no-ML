"""
bot/news_data.py
----------------
Fetches pre-market news headlines and produces:
  - sentiment_score : float in [-1, +1]
  - catalyst_type   : "earnings" | "upgrade" | "downgrade" | "macro" | "none"

Real path  : Yahoo Finance RSS feed (no API key).
Mock path  : Reproducible synthetic signals.

Extension note:
    Upgrade to Benzinga, NewsAPI, or an LLM-based sentiment scorer for
    higher-quality signals.
"""

import logging
import random
import re
from dataclasses import dataclass
from datetime import datetime

logger = logging.getLogger(__name__)

try:
    import feedparser
    _FEEDPARSER_AVAILABLE = True
except ImportError:
    _FEEDPARSER_AVAILABLE = False
    logger.warning("feedparser not installed — using mock news data.")

# ── Keyword lexicons ───────────────────────────────────────────────────────

_BULLISH_WORDS = {
    "beat", "beats", "raised", "raise", "upgrade", "upgraded", "outperform",
    "buy", "strong", "record", "surge", "jump", "soar", "rally", "growth",
    "positive", "exceeds", "top", "revenue", "profit", "acquisition",
    "buyback", "dividend", "partnership", "launched", "approval", "approved",
}

_BEARISH_WORDS = {
    "miss", "misses", "cut", "cuts", "downgrade", "downgraded", "underperform",
    "sell", "weak", "decline", "fall", "drop", "loss", "layoff", "recall",
    "investigation", "lawsuit", "warning", "below", "reduced", "disappoints",
    "disappointing", "negative", "concern", "risk",
}

_CATALYST_RE = {
    "earnings":   re.compile(r"\b(earnings|eps|revenue|q[1-4] results|quarterly)\b", re.I),
    "upgrade":    re.compile(r"\b(upgrade[ds]?|raised to|initiates? with buy|outperform)\b", re.I),
    "downgrade":  re.compile(r"\b(downgrade[ds]?|cut to|underperform|sell rating)\b", re.I),
    "macro":      re.compile(r"\b(fed|fomc|cpi|inflation|rate|gdp|jobs report|payroll)\b", re.I),
}

# ── Data model ─────────────────────────────────────────────────────────────

@dataclass
class NewsSignal:
    ticker:          str
    headline_count:  int
    sentiment_score: float   # [-1, +1]
    catalyst_type:   str     # earnings | upgrade | downgrade | macro | none
    top_headline:    str = ""


# ── Public API ─────────────────────────────────────────────────────────────

def get_news_signal(ticker: str) -> NewsSignal:
    """Return a NewsSignal for *ticker*. Falls back to mock on any error."""
    if _FEEDPARSER_AVAILABLE:
        signal = _fetch_yahoo_rss(ticker)
        if signal:
            return signal
    return _mock_news(ticker)


# ── Real data ──────────────────────────────────────────────────────────────

def _fetch_yahoo_rss(ticker: str):
    url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
    try:
        feed      = feedparser.parse(url)
        entries   = feed.get("entries", [])
        if not entries:
            return None
        headlines = [e.get("title", "") for e in entries[:10]]
        scores    = [_score_headline(h) for h in headlines]
        avg_sent  = sum(scores) / len(scores)
        catalyst  = _detect_catalyst(" ".join(headlines))
        return NewsSignal(
            ticker=ticker,
            headline_count=len(headlines),
            sentiment_score=round(avg_sent, 3),
            catalyst_type=catalyst,
            top_headline=headlines[0][:120],
        )
    except Exception as exc:
        logger.debug("Yahoo RSS error for %s: %s", ticker, exc)
        return None


# ── Scoring helpers ────────────────────────────────────────────────────────

def _score_headline(headline: str) -> float:
    tokens = set(re.findall(r"\w+", headline.lower()))
    bull   = len(tokens & _BULLISH_WORDS)
    bear   = len(tokens & _BEARISH_WORDS)
    return max(-1.0, min(1.0, (bull - bear) * 0.2))


def _detect_catalyst(text: str) -> str:
    for catalyst, pattern in _CATALYST_RE.items():
        if pattern.search(text):
            return catalyst
    return "none"


# ── Mock data ──────────────────────────────────────────────────────────────

_MOCK_CATALYSTS = ["none", "none", "none", "earnings", "upgrade", "downgrade", "macro"]

_MOCK_HEADLINES = {
    "earnings":   "{t} Reports Q1 Results: EPS Beats Estimates",
    "upgrade":    "Analyst Upgrades {t} to Outperform, Raises Price Target",
    "downgrade":  "Analyst Downgrades {t} Citing Weak Guidance",
    "macro":      "Fed Minutes Weigh on {t} Ahead of CPI Print",
    "none":       "{t} Trades Steadily; No Major Catalyst Overnight",
}

_CATALYST_SENTIMENT_BASE = {
    "earnings": 0.3, "upgrade": 0.6, "downgrade": -0.6, "macro": -0.1, "none": 0.0
}


def _mock_news(ticker: str) -> NewsSignal:
    seed     = hash(ticker + "news" + str(datetime.utcnow().date())) & 0xFFFFFFFF
    rng      = random.Random(seed)
    catalyst = rng.choice(_MOCK_CATALYSTS)
    headline = _MOCK_HEADLINES[catalyst].format(t=ticker)
    base     = _CATALYST_SENTIMENT_BASE[catalyst]
    sentiment = round(max(-1.0, min(1.0, base + rng.uniform(-0.2, 0.2))), 3)
    return NewsSignal(
        ticker=ticker,
        headline_count=rng.randint(0, 8),
        sentiment_score=sentiment,
        catalyst_type=catalyst,
        top_headline=headline,
    )
