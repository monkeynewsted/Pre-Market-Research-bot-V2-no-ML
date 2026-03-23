"""
bot/scoring.py
--------------
Rule-based scoring engine → (P_fly, P_fade, P_flat).

HOW IT WORKS
------------
1. Each rule fires or doesn't, awarding integer points on a [-∞, +∞] axis.
   Positive total → bullish lean; negative total → bearish lean.

2. Raw score converts to 3 logits:
     bull_logit =  raw / SCALE
     bear_logit = -raw / SCALE
     flat_logit =  FLAT_BASE - |raw| / SCALE   ← squeezed out by strong moves

3. softmax({bull, bear, flat}) → (P_fly, P_fade, P_flat) summing to 1.0

EXTENSION (ML path)
-------------------
Replace score_ticker() with:
    proba = trained_model.predict_proba(X_row)[0]
    return proba[fly_idx], proba[fade_idx], proba[flat_idx]
Everything downstream (decision.py, main.py) stays identical.
"""

import math

import config as cfg
from bot.features import FeatureVector


def score_ticker(fv: FeatureVector) -> tuple[float, float, float]:
    """
    Score one stock.

    Returns
    -------
    (P_fly, P_fade, P_flat) — floats summing to 1.0
    """
    raw = _raw_score(fv)
    return _to_probs(raw)


def explain(fv: FeatureVector) -> dict:
    """Return rule breakdown + probabilities (for debugging)."""
    rules = _rules(fv)
    raw   = sum(rules.values())
    p_fly, p_fade, p_flat = _to_probs(raw)
    return {
        "rules":     rules,
        "raw_score": raw,
        "P_fly":     round(p_fly,  4),
        "P_fade":    round(p_fade, 4),
        "P_flat":    round(p_flat, 4),
    }


# ── Rule engine ───────────────────────────────────────────────────────────

def _raw_score(fv: FeatureVector) -> float:
    return sum(_rules(fv).values())


def _rules(fv: FeatureVector) -> dict[str, float]:
    """
    Evaluate every rule. Returns {rule_name: points}.
    All logic here — zero logic in scoring thresholds in config.
    """
    pts = cfg.POINTS
    out: dict[str, float] = {}
    g   = fv.gap_pct
    rv  = fv.relative_volume
    s   = fv.sentiment_score
    spy = fv.spy_gap_pct

    # ── 1. Gap ────────────────────────────────────────────────────────────
    if   g >= cfg.GAP_STRONG_BULL: out["strong_bull_gap"] = pts["strong_bull_gap"]
    elif g >= cfg.GAP_WEAK_BULL:   out["weak_bull_gap"]   = pts["weak_bull_gap"]
    elif g <= cfg.GAP_STRONG_BEAR: out["strong_bear_gap"] = pts["strong_bear_gap"]
    elif g <= cfg.GAP_WEAK_BEAR:   out["weak_bear_gap"]   = pts["weak_bear_gap"]

    # ── 2. Volume (amplifies the gap direction) ───────────────────────────
    if rv >= cfg.REL_VOL_STRONG:
        key = "high_rel_vol_bull" if g >= 0 else "high_rel_vol_bear"
        out[key] = pts[key]
    elif rv >= cfg.REL_VOL_MODERATE:
        out["mod_rel_vol"] = pts["mod_rel_vol"] * (1 if g >= 0 else -1)

    # ── 3. Sentiment ──────────────────────────────────────────────────────
    if   s >= cfg.SENTIMENT_BULL: out["positive_sentiment"] = pts["positive_sentiment"]
    elif s <= cfg.SENTIMENT_BEAR: out["negative_sentiment"] = pts["negative_sentiment"]

    # ── 4. SPY context ────────────────────────────────────────────────────
    if   spy >= cfg.SPY_BULL_GAP: out["spy_bull"] = pts["spy_bull"]
    elif spy <= cfg.SPY_BEAR_GAP: out["spy_bear"] = pts["spy_bear"]

    # ── 5. Catalyst ───────────────────────────────────────────────────────
    cat = fv.catalyst_type
    if   cat == "upgrade":   out["catalyst_upgrade"]   = pts["catalyst_upgrade"]
    elif cat == "downgrade": out["catalyst_downgrade"]  = pts["catalyst_downgrade"]
    elif cat == "earnings":
        # Earnings: direction follows gap sign (beat → up, miss → down)
        out["catalyst_earnings"] = pts["catalyst_earnings"] * (1 if g >= 0 else -1)

    # ── 6. Wide premarket range → expect directional follow-through ───────
    if fv.premarket_range_pct > 0.01:
        out["range_expansion"] = pts["range_expansion"] * (1 if g >= 0 else -1)

    return out


# ── Probability conversion ─────────────────────────────────────────────────

def _to_probs(raw: float) -> tuple[float, float, float]:
    """Softmax over 3 logits → (P_fly, P_fade, P_flat)."""
    scale = cfg.SOFTMAX_SCALE
    base  = cfg.SOFTMAX_FLAT_BASE

    logits = [raw / scale, -raw / scale, base - abs(raw) / scale]
    m      = max(logits)
    exps   = [math.exp(v - m) for v in logits]
    total  = sum(exps)

    return (
        round(exps[0] / total, 4),
        round(exps[1] / total, 4),
        round(exps[2] / total, 4),
    )
