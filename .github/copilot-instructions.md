# GitHub Copilot Instructions — NFL Backtest Predictor

## Core Non-Negotiable Principle: Zero Data Leakage
Every feature, rating, and model prediction for a game in season `S`, week `T` MUST use strictly information available BEFORE kickoff of game `(S, T)`:
- **Dynamic Elo (`src/elo.py`)**: Record `home_elo_pre`, `away_elo_pre`, `elo_prob`, and `elo_spread` BEFORE updating ratings with the game's actual margin.
- **Rolling Features (`src/features.py`)**: Always apply `.shift(1)` on chronologically sorted team-game logs. Never compute season-wide averages or full-dataset scalers before splitting.
- **Walk-Forward Validation (`src/backtest.py`)**: For evaluation season `S`, fit all scalers, classifiers, and regressors ONLY on `season < S`. Never tune hyperparameters on the test seasons.
- **Pure vs. Market Models**: Keep `RegularizedEnsembleModel` 100% free of Vegas spreads/moneylines so Against-The-Spread (ATS) edge calculations remain genuinely independent of the closing market.

## Spread & Target Conventions (nflverse `games.csv`)
- `margin = home_score - away_score`
- `vegas_spread = spread_line`: **positive means the HOME team is favored** by `spread_line` points.
- Home covers ATS when `margin > vegas_spread`; Away covers when `margin < vegas_spread`; equal is a push.
- Relocated franchises are normalized in `src/data.py`: `STL -> LA`, `SD -> LAC`, `OAK -> LV`.

## Testing & Exporting
- Run `pytest -v` after any change to `src/`.
- Always keep the zero-leakage perturbation tests in `tests/test_backtest.py` passing.
- Regenerate dashboard data via `python -m src.backtest`, which updates `docs/data/backtest_results.json` and `docs/data/team_ratings.json`.
