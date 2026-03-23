"""
bot/market_data.py
------------------
Fetches premarket price and volume data.

Real path  : yfinance (free, no API key).
Mock path  : Reproducible synthetic data — always works offline.

Extension note:
    Swap _fetch_real_premarket() for Polygon.io, Tiingo, or Interactive
    Brokers to get true pre-market NBBO quotes.
"""

import logging
import random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import yfinance as yf
    _YF_AVAILABLE = True
except ImportError:
    _YF_AVAILABLE = False
    logger.warning("yfinance not installed — using mock market data.")


# ── Data model ─────────────────────────────────────────────────────────────

@dataclass
class PremarketSnapshot:
    ticker:           str
    prev_close:       float   # last regular-session close
    premarket_price:  float   # latest premarket mid price
    premarket_volume: float   # cumulative premarket share volume
    premarket_high:   float
    premarket_low:    float
    avg_volume_30d:   float   # 30-day average daily volume
    timestamp:        datetime = field(default_factory=datetime.utcnow)
    source:           str = "real"   # "real" | "mock"


# ── Public API ─────────────────────────────────────────────────────────────

def get_premarket_snapshot(ticker: str) -> PremarketSnapshot:
    """Return a PremarketSnapshot for *ticker*. Falls back to mock on error."""
    if _YF_AVAILABLE:
        snap = _fetch_real_premarket(ticker)
        if snap:
            return snap
    return _mock_premarket(ticker)


def get_spy_snapshot() -> PremarketSnapshot:
    return get_premarket_snapshot("SPY")


# ── Real data via yfinance ─────────────────────────────────────────────────

def _fetch_real_premarket(ticker: str) -> Optional[PremarketSnapshot]:
    try:
        t    = yf.Ticker(ticker)
        hist = t.history(period="2d", interval="1m", prepost=True)
        if hist.empty:
            return None

        today     = datetime.now().date()
        prev_bars = hist[hist.index.date < today]
        if prev_bars.empty:
            return None
        prev_close = float(prev_bars["Close"].iloc[-1])

        # Pre-market bars: before 09:30 today
        pm_bars = hist[
            (hist.index.date == today) &
            ((hist.index.hour < 9) |
             ((hist.index.hour == 9) & (hist.index.minute < 30)))
        ]

        if pm_bars.empty:
            premarket_price = prev_close
            premarket_volume = 0.0
            pm_high = pm_low = prev_close
        else:
            premarket_price  = float(pm_bars["Close"].iloc[-1])
            premarket_volume = float(pm_bars["Volume"].sum())
            pm_high = float(pm_bars["High"].max())
            pm_low  = float(pm_bars["Low"].min())

        hist_30 = t.history(period="30d", interval="1d")
        avg_vol = float(hist_30["Volume"].mean()) if not hist_30.empty else 1_000_000.0

        return PremarketSnapshot(
            ticker=ticker,
            prev_close=prev_close,
            premarket_price=premarket_price,
            premarket_volume=premarket_volume,
            premarket_high=pm_high,
            premarket_low=pm_low,
            avg_volume_30d=avg_vol,
            source="real",
        )
    except Exception as exc:
        logger.debug("yfinance error for %s: %s", ticker, exc)
        return None


# ── Mock / synthetic data ──────────────────────────────────────────────────

def _mock_premarket(ticker: str) -> PremarketSnapshot:
    """
    Synthetic premarket data seeded by ticker + date → reproducible per day.
    Gaps range from -5% to +5%.
    """
    seed = hash(ticker + str(datetime.utcnow().date())) & 0xFFFFFFFF
    rng  = random.Random(seed)

    prev_close       = round(rng.uniform(20, 800), 2)
    gap_pct          = rng.uniform(-0.05, 0.05)
    premarket_price  = round(prev_close * (1 + gap_pct), 2)

    range_pct        = rng.uniform(0.001, 0.015)
    premarket_high   = round(premarket_price * (1 + range_pct / 2), 2)
    premarket_low    = round(premarket_price * (1 - range_pct / 2), 2)

    avg_volume_30d   = rng.uniform(500_000, 50_000_000)
    premarket_volume = round(avg_volume_30d * rng.uniform(0.05, 0.30))

    return PremarketSnapshot(
        ticker=ticker,
        prev_close=prev_close,
        premarket_price=premarket_price,
        premarket_volume=premarket_volume,
        premarket_high=premarket_high,
        premarket_low=premarket_low,
        avg_volume_30d=avg_volume_30d,
        source="mock",
    )
