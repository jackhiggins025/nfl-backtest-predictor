"""Unit and zero-leakage tests for the NFL walk-forward backtesting pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtest import (
    compute_calibration_bins,
    compute_classification_metrics,
    evaluate_ats_buckets,
    run_walk_forward_backtest,
)
from src.data import devig_moneyline_pair, load_games, spread_to_win_prob
from src.elo import EloConfig, predict_elo_matchup, run_elo
from src.features import ENSEMBLE_FEATURE_COLS, ROLLING_FEATURE_COLS, build_features

DATA_CSV = Path("data/games.csv")


def _synthetic_games(n_seasons: int = 3, games_per_season: int = 24) -> pd.DataFrame:
    """Create a small deterministic synthetic NFL schedule for fast unit tests."""
    rng = np.random.default_rng(7)
    teams = ["BUF", "KC", "PHI", "SF", "BAL", "DET"]
    rows = []
    for s_idx in range(n_seasons):
        season = 2020 + s_idx
        for g in range(games_per_season):
            week = (g // 3) + 1
            h = teams[g % len(teams)]
            a = teams[(g + 1 + (g // len(teams))) % len(teams)]
            if h == a:
                a = teams[(g + 2) % len(teams)]
            h_score = float(rng.integers(10, 38))
            a_score = float(rng.integers(10, 38))
            margin = h_score - a_score
            spread = float(np.round(rng.uniform(-7.5, 7.5) * 2) / 2)
            rows.append(
                {
                    "game_id": f"{season}_{week:02d}_{a}_{h}_{g}",
                    "season": season,
                    "game_type": "REG",
                    "week": week,
                    "gameday": pd.Timestamp(f"{season}-09-01") + pd.Timedelta(days=7 * week),
                    "home_team": h,
                    "away_team": a,
                    "home_score": h_score,
                    "away_score": a_score,
                    "margin": margin,
                    "is_tie": int(margin == 0),
                    "home_win": 1.0 if margin > 0 else (0.0 if margin < 0 else 0.5),
                    "is_neutral": 0,
                    "is_playoff": 0,
                    "div_game": int(g % 4 == 0),
                    "home_rest": 7.0,
                    "away_rest": 7.0,
                    "is_dome": int(g % 3 == 0),
                    "temp_clean": 65.0,
                    "wind_clean": 6.0,
                    "vegas_spread": spread,
                    "vegas_home_prob": spread_to_win_prob(spread),
                }
            )
    return pd.DataFrame(rows)


def test_devig_and_spread_prob():
    # Equal -110/-110 moneylines must de-vig to exactly 0.50
    assert devig_moneyline_pair(-110, -110) == pytest.approx(0.5, abs=1e-9)
    # Heavy favorite has > 0.75 implied prob
    assert devig_moneyline_pair(-400, 320) > 0.75
    # Pick-em spread is 0.50; positive home spread is > 0.50
    assert spread_to_win_prob(0.0) == pytest.approx(0.5, abs=1e-9)
    assert spread_to_win_prob(7.0) > 0.65
    assert spread_to_win_prob(-7.0) < 0.35


def test_elo_strict_zero_leakage():
    """Perturbing game k's score must NOT alter any pre-game Elo at index <= k."""
    games_a = _synthetic_games(n_seasons=2, games_per_season=18)
    games_b = games_a.copy()

    # Flip the score of game k = 20 dramatically
    k = 20
    games_b.loc[k, "home_score"] = 70.0
    games_b.loc[k, "away_score"] = 0.0
    games_b.loc[k, "margin"] = 70.0
    games_b.loc[k, "home_win"] = 1.0

    elo_a, _ = run_elo(games_a)
    elo_b, _ = run_elo(games_b)

    # All pre-game Elo values up to and including game k must be identical
    pd.testing.assert_frame_equal(elo_a.iloc[: k + 1], elo_b.iloc[: k + 1])


def test_rolling_features_strict_zero_leakage():
    """Perturbing game k's outcome must NOT alter any rolling feature at index <= k."""
    games_a = _synthetic_games(n_seasons=2, games_per_season=24)
    games_b = games_a.copy()

    k = 25
    games_b.loc[k, "home_score"] = 80.0
    games_b.loc[k, "away_score"] = 0.0
    games_b.loc[k, "margin"] = 80.0
    games_b.loc[k, "home_win"] = 1.0

    elo_a, _ = run_elo(games_a)
    elo_b, _ = run_elo(games_b)
    feat_a, _ = build_features(pd.concat([games_a, elo_a], axis=1))
    feat_b, _ = build_features(pd.concat([games_b, elo_b], axis=1))

    pd.testing.assert_frame_equal(feat_a.iloc[: k + 1], feat_b.iloc[: k + 1])
    assert list(ROLLING_FEATURE_COLS)
    assert set(ROLLING_FEATURE_COLS).issubset(set(ENSEMBLE_FEATURE_COLS))
    assert not feat_a.isna().any().any()


def test_elo_matchup_situational_effects():
    base = predict_elo_matchup(1550, 1550, home_rest=7, away_rest=7, is_neutral=0, is_playoff=0)
    neutral = predict_elo_matchup(1550, 1550, home_rest=7, away_rest=7, is_neutral=1, is_playoff=0)
    bye = predict_elo_matchup(1550, 1550, home_rest=14, away_rest=7, is_neutral=0, is_playoff=0)
    assert neutral["elo_prob"] == pytest.approx(0.5, abs=1e-9)
    assert base["elo_prob"] > 0.5
    assert bye["elo_prob"] > base["elo_prob"]


def test_ats_bucket_accounting():
    df = pd.DataFrame(
        {
            "ens_margin": [7.0, -4.0, 3.0, 1.0],
            "vegas_spread": [3.0, -1.0, 3.0, 0.0],
            "margin": [10.0, -7.0, 3.0, -2.0],
        }
    )
    buckets = evaluate_ats_buckets(df, pred_margin_col="ens_margin", thresholds=(0.0, 2.5))
    # Game 0: edge +4 (home), margin 10 > 3 -> WIN
    # Game 1: edge -3 (away), margin -7 < -1 -> WIN
    # Game 2: edge 0 -> excluded by > 0
    # Game 3: edge +1 (home), margin -2 < 0 -> LOSS
    b0 = buckets[0]
    assert b0["wins"] == 2
    assert b0["losses"] == 1
    assert b0["pushes"] == 0
    b1 = buckets[1]
    assert b1["wins"] == 2
    assert b1["losses"] == 0


def test_metrics_and_calibration():
    y = np.array([1.0, 0.0, 1.0, 0.0, 0.5])
    p = np.array([0.8, 0.2, 0.7, 0.4, 0.5])
    m = compute_classification_metrics(y, p)
    assert m["games"] == 5
    assert m["ties"] == 1
    assert m["su_correct"] == 4
    assert m["su_accuracy"] == 1.0
    bins = compute_calibration_bins(y, p, n_bins=10)
    assert sum(b["count"] for b in bins) == 5


@pytest.mark.skipif(not DATA_CSV.exists(), reason="Real games.csv not present")
def test_real_data_walk_forward_backtest():
    """Verify full walk-forward backtest on real nflverse data."""
    games = load_games(DATA_CSV, min_season=2010, max_season=2025, completed_only=True)
    assert len(games) >= 4000
    assert not {"STL", "SD", "OAK"}.intersection(set(games["home_team"]))

    eval_df, bt, tr = run_walk_forward_backtest(
        csv_path=DATA_CSV, warmup_start=2006, eval_start=2010, eval_end=2025
    )
    assert len(eval_df) == bt["meta"]["total_eval_games"]
    assert bt["meta"]["total_eval_games"] >= 4300
    assert len(bt["seasons"]) == 16
    assert len(tr["teams"]) == 32

    # Realistic NFL out-of-sample bounds (no leakage, no broken model)
    ens = bt["models"]["ensemble"]
    vegas = bt["models"]["vegas"]
    assert 0.62 <= ens["su_accuracy"] <= 0.69
    assert 0.20 <= ens["brier_score"] <= 0.23
    assert 0.64 <= vegas["su_accuracy"] <= 0.70
    assert sum(b["count"] for b in bt["calibration"]["ensemble"]) == len(eval_df)
