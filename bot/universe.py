"""
bot/universe.py
---------------
Loads the S&P 500 ticker universe.

Real path  : Wikipedia table scrape (no API key needed).
Fallback   : Hard-coded 50-ticker sample used when the request fails.

Extension note:
    Replace with a paid data provider (Polygon, Tiingo) for a more
    reliable / always-current constituents list.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Hard-coded fallback — covers major sectors for demo purposes
_FALLBACK_TICKERS = [
    "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA", "BRK-B",
    "UNH",  "JPM",  "V",    "XOM",  "JNJ",   "PG",   "MA",   "HD",
    "CVX",  "MRK",  "LLY",  "ABBV", "PEP",   "KO",   "AVGO", "COST",
    "MCD",  "WMT",  "BAC",  "DIS",  "ADBE",  "CRM",  "NFLX", "TMO",
    "ABT",  "ACN",  "AMD",  "CMCSA","NKE",   "TXN",  "NEE",  "PM",
    "RTX",  "T",    "ORCL", "QCOM", "HON",   "UPS",  "MS",   "GS",
    "CAT",  "SPGI",
]


def get_sp500_tickers(limit: Optional[int] = None) -> list[str]:
    """
    Return a list of S&P 500 ticker symbols.

    Tries Wikipedia first, falls back to the hard-coded sample on failure.

    Parameters
    ----------
    limit : int, optional
        Cap the list (useful for fast test runs).
    """
    tickers = _fetch_from_wikipedia()

    if not tickers:
        logger.warning("Wikipedia fetch failed — using fallback ticker list.")
        tickers = _FALLBACK_TICKERS.copy()

    # yfinance expects hyphens: BRK.B → BRK-B
    tickers = [t.replace(".", "-") for t in tickers]

    if limit:
        tickers = tickers[:limit]

    logger.info("Universe loaded: %d tickers", len(tickers))
    return tickers


def _fetch_from_wikipedia() -> list[str]:
    """Scrape S&P 500 tickers from Wikipedia's constituent table."""
    try:
        import pandas as pd
        import requests
        url    = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        tables = pd.read_html(requests.get(url, timeout=10).text)
        return tables[0]["Symbol"].str.upper().tolist()
    except Exception as exc:
        logger.debug("Wikipedia scrape error: %s", exc)
        return []
