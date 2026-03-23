"""
config.py
---------
Central configuration for the pre-market research bot.
All tuneable parameters live here — nothing buried in logic files.
"""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Universe ───────────────────────────────────────────────────────────────
# Set to None to scan the full S&P 500; set an int for faster testing
TICKER_LIMIT: int | None = None   # e.g. 30 for a quick smoke-test

# ── Market session ─────────────────────────────────────────────────────────
MARKET_OPEN_HOUR   = 9
MARKET_OPEN_MINUTE = 30
LABEL_WINDOW_MIN   = 5            # minutes after open used for labelling

# ── Scoring thresholds ─────────────────────────────────────────────────────
GAP_STRONG_BULL  =  0.03          # +3%  → strong bullish gap
GAP_WEAK_BULL    =  0.01          # +1%  → mild bullish gap
GAP_WEAK_BEAR    = -0.01          # -1%  → mild bearish gap
GAP_STRONG_BEAR  = -0.03          # -3%  → strong bearish gap

REL_VOL_STRONG   = 2.0            # 2×   → strong relative volume
REL_VOL_MODERATE = 1.2            # 1.2× → moderate relative volume

SENTIMENT_BULL   =  0.4           # >= +0.4 → bullish sentiment
SENTIMENT_BEAR   = -0.4           # <= -0.4 → bearish sentiment

SPY_BULL_GAP     =  0.005         # SPY up >= +0.5% → supportive market
SPY_BEAR_GAP     = -0.005         # SPY down <= -0.5% → hostile market

# ── Labelling ─────────────────────────────────────────────────────────────
FLY_THRESHOLD    =  0.005         # +0.5% in 5 min → "fly"
FADE_THRESHOLD   = -0.005         # -0.5% in 5 min → "fade"

# ── Rule point values ─────────────────────────────────────────────────────
# Positive = bullish evidence, negative = bearish evidence.
POINTS = {
    "strong_bull_gap":    4,
    "weak_bull_gap":      2,
    "strong_bear_gap":   -4,
    "weak_bear_gap":     -2,
    "high_rel_vol_bull":  2,
    "high_rel_vol_bear": -2,
    "mod_rel_vol":        1,
    "positive_sentiment": 2,
    "negative_sentiment":-2,
    "spy_bull":           1,
    "spy_bear":          -1,
    "catalyst_earnings":  2,
    "catalyst_upgrade":   2,
    "catalyst_downgrade": -2,
    "range_expansion":    1,
}

# ── Softmax conversion ────────────────────────────────────────────────────
SOFTMAX_SCALE     = 6.0
SOFTMAX_FLAT_BASE = 1.5

# ── Decision layer ────────────────────────────────────────────────────────
EDGE_THRESHOLD = 0.60             # below this → "no_edge"

# ── Output ────────────────────────────────────────────────────────────────
TOP_N = 10
