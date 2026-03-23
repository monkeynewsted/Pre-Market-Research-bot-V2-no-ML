"""
bot/labeling.py
---------------
Post-market-open labelling system.

WORKFLOW
--------
  Morning (pre-open)  → run main.py → predictions CSV saved
  After 9:35 ET       → python main.py --label outputs/predictions_<date>.csv
  Repeat for 30+ days → train ML model on labelled_*.csv files

Each labelled row gains:
  open_930  : 9:30 open price
  price_935 : price at 9:35 (5th 1-min bar close)
  return_5m : (price_935 - open_930) / open_930
  label     : fly | fade | flat   ← ground truth for ML
"""

import logging
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import pandas as pd

import config as cfg

logger = logging.getLogger(__name__)

try:
    import yfinance as yf
    _YF_AVAILABLE = True
except ImportError:
    _YF_AVAILABLE = False


# ── Public API ─────────────────────────────────────────────────────────────

def label_from_csv(predictions_csv: Path, output_csv: Optional[Path] = None) -> pd.DataFrame:
    """
    Append true labels to a predictions CSV and save.

    Parameters
    ----------
    predictions_csv : Path to CSV produced by main.py
    output_csv      : Where to write the enriched file (default: outputs/labelled_<date>.csv)
    """
    df = pd.read_csv(predictions_csv)
    if "ticker" not in df.columns:
        raise ValueError("CSV must contain a 'ticker' column.")

    label_rows = [_label_one(t) for t in df["ticker"].tolist()]
    enriched   = df.merge(pd.DataFrame(label_rows), on="ticker", how="left")

    if output_csv is None:
        output_csv = cfg.OUTPUT_DIR / f"labelled_{date.today().isoformat()}.csv"

    enriched.to_csv(output_csv, index=False)
    logger.info("Labelled data saved → %s", output_csv)
    return enriched


def label_single(open_930: float, price_935: float) -> str:
    """Assign fly / fade / flat from two price points."""
    if open_930 == 0:
        return "flat"
    ret = (price_935 - open_930) / open_930
    if ret >= cfg.FLY_THRESHOLD:
        return "fly"
    if ret <= cfg.FADE_THRESHOLD:
        return "fade"
    return "flat"


# ── Internal ───────────────────────────────────────────────────────────────

def _label_one(ticker: str) -> dict:
    base = {"ticker": ticker, "open_930": None, "price_935": None,
            "return_5m": None, "label": None}

    if not _YF_AVAILABLE:
        return base

    try:
        t    = yf.Ticker(ticker)
        hist = t.history(period="1d", interval="1m", prepost=False)
        if hist.empty:
            return base

        today    = datetime.now().date()
        bars     = hist[hist.index.date == today]
        b930     = bars[(bars.index.hour == 9) & (bars.index.minute == 30)]
        b935     = bars[(bars.index.hour == 9) & (bars.index.minute == 35)]

        if b930.empty or b935.empty:
            return base

        open_930  = float(b930["Open"].iloc[0])
        price_935 = float(b935["Close"].iloc[0])
        ret       = (price_935 - open_930) / open_930 if open_930 else 0.0

        return {
            "ticker":    ticker,
            "open_930":  round(open_930, 4),
            "price_935": round(price_935, 4),
            "return_5m": round(ret, 5),
            "label":     label_single(open_930, price_935),
        }
    except Exception as exc:
        logger.debug("Label error %s: %s", ticker, exc)
        return base
