# NFL Walk-Forward Backtested Game Predictor

A strictly out-of-sample, zero-data-leakage NFL game prediction & backtesting engine built on real historical [nflverse](https://github.com/nflverse/nfldata) game data, paired with an interactive GitHub Pages dashboard and live Matchup Predictor.

## Verified Out-of-Sample Backtest Results (2010–2025)

Evaluated strictly via **expanding-window walk-forward validation** across **16 complete NFL seasons (4,363 games, 2010–2025)** after a 4-season warmup (2006–2009). For every evaluation season `S`, all ML models and scalers are fit **strictly on seasons `< S`**, and Elo/rolling features are computed strictly pre-game (`.shift(1)`).

| Model | Games | SU Record (W-L-T) | SU Accuracy | Brier Score ↓ | Log-Loss ↓ | Margin MAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dynamic NFL Elo** | 4,363 | 2,816-1,534-13 | 64.74% | 0.22000 | 0.63136 | 10.375 pts |
| **Rolling Efficiency + Situational** | 4,363 | 2,778-1,572-13 | 63.86% | 0.22090 | 0.63342 | 10.368 pts |
| **Regularized Ensemble (Pure Model)** | 4,363 | 2,807-1,543-13 | **64.53%** | **0.21950** | **0.63024** | **10.340 pts** |
| **Market-Informed Ensemble** | 4,363 | 2,891-1,459-13 | **66.46%** | 0.21070 | 0.61057 | — |
| **Vegas Closing Line** | 4,363 | 2,888-1,462-13 | 66.39% | 0.21054 | 0.61008 | 10.054 pts |

### Against The Spread (ATS) Edge Buckets — Pure Ensemble vs. Vegas Closing Spread (-110 Odds)

Because the **Regularized Ensemble (Pure Model)** uses **zero Vegas/market inputs**, its projected spread can be honestly tested against closing Vegas spreads at standard `-110` vig (break-even = `52.38%`):

| Edge Bucket | Bets | W-L-P | ATS Win % | Flat Profit (u) | Flat ROI | Q-Kelly Final (100u start) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All Games (>0 pts) | 4,363 | 2,149-2,105-109 | 50.52% | -166.50u | -3.56% | 38.01u |
| Edge >= 1.5 pts | 2,507 | 1,248-1,191-68 | 51.17% | -62.10u | -2.31% | 38.01u |
| Edge >= 3.0 pts | 1,214 | 602-583-29 | 50.80% | -39.30u | -3.01% | 41.58u |
| Edge >= 4.5 pts | 537 | 272-255-10 | 51.61% | -8.50u | -1.47% | 67.47u |
| Edge >= 6.0 pts | 201 | 98-100-3 | 49.49% | -12.00u | -5.51% | 66.43u |

> **Why report honest negative-vig ATS numbers?** Vegas closing lines are among the most efficient markets in the world. A zero-leakage box-score + Elo model achieves ~50.5–51.6% ATS against closing lines (close to coin-flip before the 4.5% sportsbook vig), demonstrating genuine calibration without overfitting or hindsight leakage.

## Architecture

- `src/data.py` — Downloads & cleans `nflverse/nfldata/master/data/games.csv`, normalizes relocated franchises (`STL -> LA`, `SD -> LAC`, `OAK -> LV`), de-vigs American moneylines.
- `src/elo.py` — **Model 1**: Enhanced Dynamic NFL Elo with MOV multiplier, autocorrelation damping, home-field advantage, rest/bye adjustment, playoff multiplier, and 1/3 offseason mean reversion.
- `src/features.py` — Strictly shifted (`.shift(1)`) EWMA rolling net points, offensive/defensive points, opponent-Elo-adjusted (SOS) point differential, recent form, and situational flags (rest, bye, dome, cold, wind, divisional, neutral site, playoff).
- `src/model.py` — **Model 2** (Rolling Efficiency Logistic/Ridge), **Model 3** (Regularized Pure Ensemble: Logistic + Gradient Boosted + Elo), and **Model 4** (Market-Informed Reference Ensemble).
- `src/backtest.py` — Strict expanding-window walk-forward backtest runner & JSON exporter (`docs/data/backtest_results.json`, `docs/data/team_ratings.json`).
- `tests/test_backtest.py` — Unit tests + strict causal perturbation tests proving zero data leakage in Elo and rolling features.
- `docs/` — Interactive GitHub Pages dashboard (Chart.js) with season-by-season charts, calibration diagram, cumulative ATS curves, power rankings, and a **Live NFL Matchup Predictor**.

## Quick Start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.backtest
pytest -v
```

To preview the dashboard locally:
```bash
python -m http.server 8000 --directory docs
```
