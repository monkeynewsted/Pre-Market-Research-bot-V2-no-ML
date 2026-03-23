"""
bot/decision.py
---------------
Final decision layer — sits between scoring and output.

Takes (P_fly, P_fade, P_flat) from scoring.py and produces:
  - final_prediction : "fly" | "fade" | "flat" | "no_edge"
  - confidence       : float (the winning probability)

RULE
----
  winner = argmax(P_fly, P_fade, P_flat)
  if winner is "flat"          → no_edge   (flat is never an actionable call)
  if confidence < EDGE_THRESHOLD → no_edge  (not enough conviction)
  else                         → fly | fade

This keeps the actionable output clean: TOP LONG and TOP SHORT only contain
stocks where the model has a real directional view.
"""

from dataclasses import dataclass

import config as cfg


@dataclass
class Decision:
    ticker:            str
    P_fly:             float
    P_fade:            float
    P_flat:            float
    final_prediction:  str    # "fly" | "fade" | "no_edge"
    confidence:        float  # winning probability, e.g. 0.82


def make_decision(ticker: str, p_fly: float, p_fade: float, p_flat: float) -> Decision:
    """
    Convert raw probabilities into a final actionable decision.

    Parameters
    ----------
    ticker            : stock symbol
    p_fly, p_fade, p_flat : probabilities from scoring.score_ticker()

    Returns
    -------
    Decision dataclass
    """
    # Find the highest-probability class
    candidates    = {"fly": p_fly, "fade": p_fade, "flat": p_flat}
    best_class    = max(candidates, key=candidates.__getitem__)
    confidence    = candidates[best_class]

    # Flat is never an actionable call → demote to no_edge
    if best_class == "flat":
        return Decision(ticker, p_fly, p_fade, p_flat, "no_edge", confidence)

    # Insufficient conviction → no_edge
    if confidence < cfg.EDGE_THRESHOLD:
        return Decision(ticker, p_fly, p_fade, p_flat, "no_edge", confidence)

    return Decision(ticker, p_fly, p_fade, p_flat, best_class, confidence)


def group_decisions(decisions: list[Decision]) -> dict[str, list[Decision]]:
    """
    Split a list of Decisions into three sorted groups:
      "fly"     → TOP LONG   (sorted by confidence desc)
      "fade"    → TOP SHORT  (sorted by confidence desc)
      "no_edge" → NO EDGE    (sorted by confidence desc)
    """
    groups: dict[str, list[Decision]] = {"fly": [], "fade": [], "no_edge": []}

    for d in decisions:
        groups[d.final_prediction].append(d)

    for key in groups:
        groups[key].sort(key=lambda x: x.confidence, reverse=True)

    return groups
