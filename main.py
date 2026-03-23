"""
main.py
-------
Pre-market research bot — orchestration entry point.

USAGE
-----
    # Full S&P 500 scan
    python main.py

    # Quick demo (30 tickers, purely synthetic data)
    python main.py --limit 30 --mock

    # Label a prior predictions file after 9:35 ET
    python main.py --label outputs/predictions_2024-01-15.csv

    # Verbose debug logging
    python main.py --limit 10 --mock --verbose

HOW TO EXTEND TO ML
--------------------
Once you have ~30 labelled days of data:

    1. Load all outputs/labelled_*.csv into one DataFrame.

    2. Define features:
         FEATURE_COLS = [
             "gap_pct", "relative_volume", "premarket_range_pct",
             "dist_from_pm_high", "spy_gap_pct", "sentiment_score",
         ]
         df = pd.get_dummies(df, columns=["catalyst_type"])
         FEATURE_COLS += [c for c in df if c.startswith("catalyst_type_")]

    3. Train:
         from sklearn.ensemble import GradientBoostingClassifier
         model = GradientBoostingClassifier()
         model.fit(df[FEATURE_COLS], df["label"])

    4. In scoring.py, replace score_ticker() body with:
         proba   = model.predict_proba(X_row)[0]
         classes = list(model.classes_)           # e.g. ["fade","flat","fly"]
         return (proba[classes.index("fly")],
                 proba[classes.index("fade")],
                 proba[classes.index("flat")])

    Everything else (decision.py, output, CSV) stays identical.
"""

import argparse
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import pandas as pd

import config as cfg
from bot.decision    import Decision, group_decisions, make_decision
from bot.features    import compute_features, feature_vector_to_dict
from bot.labeling    import label_from_csv
from bot.market_data import get_premarket_snapshot, get_spy_snapshot
from bot.news_data   import get_news_signal
from bot.scoring     import score_ticker
from bot.universe    import get_sp500_tickers

# ── Logging ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


# ── Scan ──────────────────────────────────────────────────────────────────

def run_scan(tickers: list[str], spy_snap) -> tuple[pd.DataFrame, list[Decision]]:
    """
    Scan all tickers (parallel I/O via threads).

    Returns
    -------
    df        : full feature + probability DataFrame
    decisions : list of Decision objects (one per ticker)
    """
    rows: list[dict]     = []
    decisions: list[Decision] = []

    def process_one(ticker: str) -> tuple[dict, Decision] | None:
        try:
            snap            = get_premarket_snapshot(ticker)
            news            = get_news_signal(ticker)
            fv              = compute_features(snap, news, spy_snap)
            p_fly, p_fade, p_flat = score_ticker(fv)
            decision        = make_decision(ticker, p_fly, p_fade, p_flat)

            row = feature_vector_to_dict(fv)
            row.update({
                "P_fly":             p_fly,
                "P_fade":            p_fade,
                "P_flat":            p_flat,
                "final_prediction":  decision.final_prediction,
                "confidence":        decision.confidence,
            })
            return row, decision
        except Exception as exc:
            logger.warning("Error processing %s: %s", ticker, exc)
            return None

    logger.info("Scanning %d tickers …", len(tickers))

    # Progress counter without tqdm dependency
    total     = len(tickers)
    completed = 0

    with ThreadPoolExecutor(max_workers=20) as pool:
        futures = {pool.submit(process_one, t): t for t in tickers}
        for future in as_completed(futures):
            completed += 1
            if completed % max(1, total // 10) == 0 or completed == total:
                logger.info("  %d / %d tickers processed …", completed, total)
            result = future.result()
            if result:
                row, dec = result
                rows.append(row)
                decisions.append(dec)

    df = pd.DataFrame(rows)
    df.insert(0, "date", date.today().isoformat())
    return df, decisions


# ── Output ────────────────────────────────────────────────────────────────

def save_csv(df: pd.DataFrame) -> Path:
    """Write results CSV and return its path."""
    today    = date.today().isoformat()
    out_path = cfg.OUTPUT_DIR / f"predictions_{today}.csv"

    # Canonical columns first, then everything else
    core = [
        "date", "ticker", "gap_pct", "premarket_volume", "sentiment_score",
        "P_fly", "P_fade", "P_flat", "final_prediction", "confidence",
    ]
    extras = [c for c in df.columns if c not in core]
    df[core + extras].to_csv(out_path, index=False)
    logger.info("CSV saved → %s", out_path)
    return out_path


def print_report(groups: dict[str, list[Decision]]) -> None:
    """Print the polished 3-section console report."""
    n = cfg.TOP_N

    # ── TOP LONG ──────────────────────────────────────────────────────────
    print("\n" + "═" * 50)
    print("🔥  TOP LONG  (FLY)")
    print("─" * 50)
    longs = groups["fly"][:n]
    if longs:
        for d in longs:
            bar = _conf_bar(d.confidence)
            print(f"  {d.ticker:<8}  {d.confidence*100:5.0f}% confidence  {bar}")
    else:
        print("  (no stocks with sufficient bullish edge today)")

    # ── TOP SHORT ─────────────────────────────────────────────────────────
    print("\n" + "═" * 50)
    print("🔻  TOP SHORT  (FADE)")
    print("─" * 50)
    shorts = groups["fade"][:n]
    if shorts:
        for d in shorts:
            bar = _conf_bar(d.confidence)
            print(f"  {d.ticker:<8}  {d.confidence*100:5.0f}% confidence  {bar}")
    else:
        print("  (no stocks with sufficient bearish edge today)")

    # ── NO EDGE ───────────────────────────────────────────────────────────
    print("\n" + "═" * 50)
    print("⚠️   NO EDGE  (below confidence threshold)")
    print("─" * 50)
    no_edge = groups["no_edge"][:n]
    if no_edge:
        for d in no_edge:
            best_dir = "fly " if d.P_fly >= d.P_fade else "fade"
            print(f"  {d.ticker:<8}  {d.confidence*100:5.0f}% ({best_dir})  — insufficient edge")
    else:
        print("  (all stocks classified with edge)")

    print("═" * 50)


def _conf_bar(conf: float, width: int = 12) -> str:
    """Simple ASCII confidence bar, e.g. '████████░░░░'"""
    filled = round(conf * width)
    return "█" * filled + "░" * (width - filled)


# ── Stats summary ─────────────────────────────────────────────────────────

def print_stats(df: pd.DataFrame) -> None:
    total   = len(df)
    n_long  = (df["final_prediction"] == "fly").sum()
    n_short = (df["final_prediction"] == "fade").sum()
    n_no    = (df["final_prediction"] == "no_edge").sum()
    avg_conf = df["confidence"].mean()

    print(f"\n  Tickers scanned : {total}")
    print(f"  TOP LONG        : {n_long}")
    print(f"  TOP SHORT       : {n_short}")
    print(f"  NO EDGE         : {n_no}")
    print(f"  Avg confidence  : {avg_conf:.1%}")
    print(f"  Edge threshold  : {cfg.EDGE_THRESHOLD:.0%}\n")


# ── CLI ───────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pre-market research bot")
    p.add_argument("--limit",   type=int,  default=cfg.TICKER_LIMIT,
                   help="Max tickers to scan (default: full S&P 500)")
    p.add_argument("--mock",    action="store_true",
                   help="Force synthetic data (no network required)")
    p.add_argument("--label",   type=Path, default=None, metavar="CSV",
                   help="Label a predictions CSV after 9:35 ET")
    p.add_argument("--verbose", action="store_true",
                   help="Enable DEBUG logging")
    return p.parse_args()


# ── Entry point ───────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # ── Label mode ────────────────────────────────────────────────────────
    if args.label:
        logger.info("Labelling: %s", args.label)
        enriched = label_from_csv(args.label)
        dist = enriched["label"].value_counts(normalize=True)
        print("\nActual label distribution:")
        for lbl, pct in dist.items():
            print(f"  {lbl:<6} {pct:.1%}")
        sys.exit(0)

    # ── Force mock data if requested ──────────────────────────────────────
    if args.mock:
        import bot.market_data as md
        import bot.news_data   as nd
        md._YF_AVAILABLE          = False
        nd._FEEDPARSER_AVAILABLE  = False
        logger.info("Mock mode: all data is synthetic.")

    # ── Load universe ─────────────────────────────────────────────────────
    tickers = get_sp500_tickers(limit=args.limit)

    # ── SPY context (shared across all tickers) ───────────────────────────
    logger.info("Fetching SPY snapshot …")
    spy_snap = get_spy_snapshot()
    spy_gap  = (spy_snap.premarket_price / spy_snap.prev_close - 1) * 100
    logger.info("SPY premarket gap: %+.2f%%", spy_gap)

    # ── Main scan ──────────────────────────────────────────────────────────
    df, decisions = run_scan(tickers, spy_snap)

    # ── Group decisions ────────────────────────────────────────────────────
    groups = group_decisions(decisions)

    # ── Print report ───────────────────────────────────────────────────────
    print_report(groups)
    print_stats(df)

    # ── Save CSV ───────────────────────────────────────────────────────────
    csv_path = save_csv(df)
    print(f"Full results: {csv_path}")
    print(f"\nTo label after market opens (run after 9:35 ET):")
    print(f"  python main.py --label {csv_path}\n")


if __name__ == "__main__":
    main()
