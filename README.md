# Pre-Market Research Bot  v2

A modular, production-style Python bot that scans S&P 500 stocks before
market open and outputs a **final directional decision** with confidence score.

> **Research only — no trading, no broker API.**

---

## Sample Output

```
══════════════════════════════════════════════════
🔥  TOP LONG  (FLY)
──────────────────────────────────────────────────
  TSLA      82% confidence  ██████████░░
  NVDA      76% confidence  █████████░░░
  COST      71% confidence  █████████░░░

══════════════════════════════════════════════════
🔻  TOP SHORT  (FADE)
──────────────────────────────────────────────────
  AMD       74% confidence  █████████░░░
  META      68% confidence  ████████░░░░

══════════════════════════════════════════════════
⚠️   NO EDGE  (below confidence threshold)
──────────────────────────────────────────────────
  AAPL      55% (fly )  — insufficient edge
  MSFT      51% (fade)  — insufficient edge
══════════════════════════════════════════════════
```

---

## Project Structure

```
project/
├── config.py          ← all tuneable parameters + thresholds
├── main.py            ← CLI entry point / orchestrator
├── requirements.txt
├── README.md
├── data/              ← (reserved for cached inputs)
├── outputs/           ← CSV predictions + labelled datasets
└── bot/
    ├── universe.py    ← S&P 500 ticker list
    ├── market_data.py ← premarket price / volume (yfinance + mock)
    ├── news_data.py   ← headlines + keyword sentiment (Yahoo RSS + mock)
    ├── features.py    ← 11 derived features per ticker
    ├── scoring.py     ← rule-based → (P_fly, P_fade, P_flat)
    ├── decision.py    ← converts probs → fly | fade | no_edge + confidence
    └── labeling.py    ← post-open ground-truth labels for ML training
```

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Demo run — 30 tickers, synthetic data, no network needed
python main.py --limit 30 --mock

# Real data scan (before market open)
python main.py

# Label yesterday's predictions after 9:35 ET
python main.py --label outputs/predictions_2024-01-15.csv
```

---

## How the Decision Layer Works

```
P_fly, P_fade, P_flat = scoring.score_ticker(feature_vector)
         ↓
decision.make_decision()
         ↓
winner = argmax(P_fly, P_fade, P_flat)

if winner == "flat"           → no_edge
if confidence < 0.60          → no_edge
else                          → fly  or  fade
```

The `EDGE_THRESHOLD` (default 0.60) is tunable in `config.py`.
Stocks without a strong directional conviction land in NO EDGE.

---

## CSV Output

| Column | Description |
|--------|-------------|
| `date` | Scan date |
| `ticker` | Symbol |
| `gap_pct` | Pre-market gap % |
| `premarket_volume` | Raw pre-market volume |
| `sentiment_score` | News sentiment [-1, +1] |
| `P_fly` | Probability of bullish 5-min move |
| `P_fade` | Probability of bearish 5-min move |
| `P_flat` | Probability of flat 5-min move |
| `final_prediction` | fly / fade / no_edge |
| `confidence` | Winning probability |

---

## Labelling for ML Training

```bash
# Run after 9:35 ET to attach ground-truth labels
python main.py --label outputs/predictions_2024-01-15.csv
# Saves: outputs/labelled_2024-01-15.csv
```

New columns added: `open_930`, `price_935`, `return_5m`, `label` (fly/fade/flat).

---

## Extending to Machine Learning

After accumulating **~30 labelled days**:

```python
import glob, pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

# 1. Load all labelled data
df = pd.concat([pd.read_csv(f) for f in glob.glob("outputs/labelled_*.csv")])
df = df.dropna(subset=["label"])
df = pd.get_dummies(df, columns=["catalyst_type"])

FEATURES = ["gap_pct", "relative_volume", "premarket_range_pct",
            "dist_from_pm_high", "spy_gap_pct", "sentiment_score",
            *[c for c in df if c.startswith("catalyst_type_")]]

# 2. Train
model = GradientBoostingClassifier(n_estimators=200, max_depth=4)
model.fit(df[FEATURES], df["label"])

# 3. Plug in (replace scoring.score_ticker body with):
#    proba   = model.predict_proba(X_row)[0]
#    classes = list(model.classes_)
#    return (proba[classes.index("fly")],
#            proba[classes.index("fade")],
#            proba[classes.index("flat")])
#
# Everything else (decision.py, output, CSV) stays identical.
```

---

## Configuration (`config.py`)

| Parameter | Default | Effect |
|-----------|---------|--------|
| `TICKER_LIMIT` | `None` | Set to 30 for fast testing |
| `EDGE_THRESHOLD` | `0.60` | Min confidence for fly/fade call |
| `GAP_STRONG_BULL` | `0.03` | +3% gap = strong bull signal |
| `FLY_THRESHOLD` | `0.005` | +0.5% in 5 min = fly label |
| `SOFTMAX_SCALE` | `6.0` | Controls probability sharpness |
