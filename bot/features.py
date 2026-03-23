"""
bot/features.py
---------------
Builds the FeatureVector for one ticker from raw data objects.

All derived arithmetic lives here so that scoring.py only sees clean numbers,
and any future ML pipeline can consume the same FeatureVector directly.
"""

from dataclasses import asdict, dataclass

from bot.market_data import PremarketSnapshot
from bot.news_data   import NewsSignal


@dataclass
class FeatureVector:
    # Identity
    ticker: str

    # Gap
    gap_pct:     float   # (premarket_price - prev_close) / prev_close
    abs_gap_pct: float   # |gap_pct| — useful for volatility models

    # Volume
    premarket_volume: float   # raw pre-market shares
    relative_volume:  float   # premarket_volume / expected_premarket_volume
                               # (expected = 15% of 30-day avg daily volume)

    # Price structure
    premarket_range_pct:  float  # (high - low) / prev_close
    dist_from_pm_high:    float  # (pm_high - pm_price) / pm_high
                                  # 0 = currently at the premarket high

    # Market context
    spy_gap_pct: float

    # News
    sentiment_score: float   # [-1, +1]
    catalyst_type:   str     # earnings | upgrade | downgrade | macro | none
    headline_count:  int

    # Meta
    prev_close:      float
    premarket_price: float
    data_source:     str     # "real" | "mock"


def compute_features(
    snap:     PremarketSnapshot,
    news:     NewsSignal,
    spy_snap: PremarketSnapshot,
) -> FeatureVector:
    """Derive all features from raw snapshot + news objects."""

    gap_pct = _pct(snap.prev_close, snap.premarket_price)

    # Relative volume: compare against 15% of avg daily vol as PM baseline
    expected_pm_vol = snap.avg_volume_30d * 0.15
    relative_volume = (snap.premarket_volume / expected_pm_vol
                       if expected_pm_vol > 0 else 0.0)

    premarket_range_pct = (
        (snap.premarket_high - snap.premarket_low) / snap.prev_close
        if snap.prev_close > 0 else 0.0
    )

    dist_from_pm_high = (
        (snap.premarket_high - snap.premarket_price) / snap.premarket_high
        if snap.premarket_high > 0 else 0.0
    )

    spy_gap_pct = _pct(spy_snap.prev_close, spy_snap.premarket_price)

    return FeatureVector(
        ticker=snap.ticker,
        gap_pct=round(gap_pct, 5),
        abs_gap_pct=round(abs(gap_pct), 5),
        premarket_volume=snap.premarket_volume,
        relative_volume=round(relative_volume, 3),
        premarket_range_pct=round(premarket_range_pct, 5),
        dist_from_pm_high=round(dist_from_pm_high, 5),
        spy_gap_pct=round(spy_gap_pct, 5),
        sentiment_score=news.sentiment_score,
        catalyst_type=news.catalyst_type,
        headline_count=news.headline_count,
        prev_close=snap.prev_close,
        premarket_price=snap.premarket_price,
        data_source=snap.source,
    )


def feature_vector_to_dict(fv: FeatureVector) -> dict:
    """Serialise a FeatureVector to a plain dict (for DataFrame / CSV)."""
    return asdict(fv)


def _pct(base: float, new: float) -> float:
    return (new - base) / base if base != 0 else 0.0
