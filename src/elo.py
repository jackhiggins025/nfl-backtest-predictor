"""Model 1: Enhanced Dynamic NFL Elo Rating System (strictly sequential, zero leakage)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EloConfig:
    base_rating: float = 1500.0
    k_factor: float = 20.0
    hfa_elo: float = 48.0          # ~1.92 pts home-field advantage
    rest_elo_per_day: float = 3.5  # Bye-week (~+7d) adds ~24.5 Elo (~1.0 pt)
    rest_diff_cap: float = 7.0
    playoff_mult: float = 1.20     # Stronger separation in postseason
    season_regression: float = 1.0 / 3.0
    regression_mean: float = 1505.0
    elo_per_point: float = 25.0


def elo_diff_to_prob(elo_diff: float) -> float:
    """Convert Elo difference (home - away, adjusted) to home win probability."""
    return 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))


def compute_mov_multiplier(margin: float, winner_elo_diff: float) -> float:
    """FiveThirtyEight-style Margin of Victory multiplier with autocorrelation damping."""
    return math.log(abs(margin) + 1.0) * (2.2 / (winner_elo_diff * 0.001 + 2.2))


def predict_elo_matchup(
    home_elo: float,
    away_elo: float,
    home_rest: float = 7.0,
    away_rest: float = 7.0,
    is_neutral: int = 0,
    is_playoff: int = 0,
    config: EloConfig = EloConfig(),
) -> dict[str, float]:
    """Compute pre-game Elo differential, win probability, and projected spread."""
    hfa = 0.0 if is_neutral else config.hfa_elo
    rest_diff = float(
        np.clip(home_rest - away_rest, -config.rest_diff_cap, config.rest_diff_cap)
    )
    rest_adj = rest_diff * config.rest_elo_per_day

    raw_diff = (home_elo - away_elo) + hfa + rest_adj
    eff_diff = raw_diff * config.playoff_mult if is_playoff else raw_diff

    prob = elo_diff_to_prob(eff_diff)
    spread = eff_diff / config.elo_per_point
    return {
        "elo_diff": float(eff_diff),
        "elo_prob": float(prob),
        "elo_spread": float(spread),
    }


def run_elo(
    games: pd.DataFrame,
    config: EloConfig = EloConfig(),
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run strictly sequential Elo over chronologically sorted games.

    Returns pre-game Elo features aligned to games.index and final post-game ratings.
    """
    ratings: dict[str, float] = {}
    prev_season: int | None = None

    home_pre = np.empty(len(games), dtype=float)
    away_pre = np.empty(len(games), dtype=float)
    elo_diffs = np.empty(len(games), dtype=float)
    elo_probs = np.empty(len(games), dtype=float)
    elo_spreads = np.empty(len(games), dtype=float)

    for idx, row in enumerate(games.itertuples(index=False)):
        season = int(row.season)
        if prev_season is not None and season != prev_season:
            for team in list(ratings.keys()):
                ratings[team] = (
                    (1.0 - config.season_regression) * ratings[team]
                    + config.season_regression * config.regression_mean
                )
        prev_season = season

        h_team = str(row.home_team)
        a_team = str(row.away_team)
        h_elo = ratings.get(h_team, config.base_rating)
        a_elo = ratings.get(a_team, config.base_rating)

        pred = predict_elo_matchup(
            home_elo=h_elo,
            away_elo=a_elo,
            home_rest=float(row.home_rest),
            away_rest=float(row.away_rest),
            is_neutral=int(row.is_neutral),
            is_playoff=int(row.is_playoff),
            config=config,
        )

        home_pre[idx] = h_elo
        away_pre[idx] = a_elo
        elo_diffs[idx] = pred["elo_diff"]
        elo_probs[idx] = pred["elo_prob"]
        elo_spreads[idx] = pred["elo_spread"]

        # Update ratings strictly AFTER observing the completed game result
        margin = float(row.margin)
        actual = float(row.home_win)
        expected = pred["elo_prob"]

        if margin > 0:
            winner_elo_diff = pred["elo_diff"]
        elif margin < 0:
            winner_elo_diff = -pred["elo_diff"]
        else:
            winner_elo_diff = 0.0

        mov_mult = compute_mov_multiplier(margin, winner_elo_diff)
        k_eff = config.k_factor * (1.15 if int(row.is_playoff) else 1.0)
        shift = k_eff * mov_mult * (actual - expected)

        ratings[h_team] = h_elo + shift
        ratings[a_team] = a_elo - shift

    elo_df = pd.DataFrame(
        {
            "home_elo_pre": home_pre,
            "away_elo_pre": away_pre,
            "elo_diff": elo_diffs,
            "elo_prob": elo_probs,
            "elo_spread": elo_spreads,
        },
        index=games.index,
    )
    return elo_df, ratings
