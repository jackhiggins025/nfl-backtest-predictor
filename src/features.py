"""Strictly causal (zero-leakage) rolling efficiency & situational feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

ROLLING_FEATURE_COLS: list[str] = [
    "pd_ewm6_diff",
    "pd_ewm14_diff",
    "pf_ewm8_diff",
    "pa_ewm8_diff",
    "sos_pd_ewm8_diff",
    "win_rate_ewm8_diff",
    "form_diff",
    "season_pd_diff",
    "rest_diff",
    "is_home_field",
    "div_game",
    "is_playoff",
    "is_dome",
    "cold_weather",
    "high_wind",
    "home_bye",
    "away_bye",
]

ENSEMBLE_FEATURE_COLS: list[str] = [
    "elo_diff",
    "elo_prob",
    *ROLLING_FEATURE_COLS,
]


def _build_team_game_log(games: pd.DataFrame) -> pd.DataFrame:
    """Expand game-level DataFrame into two chronological rows per game (home & away)."""
    home = pd.DataFrame(
        {
            "game_idx": games.index,
            "season": games["season"].values,
            "week": games["week"].values,
            "gameday": games["gameday"].values,
            "game_id": games["game_id"].values,
            "team": games["home_team"].values,
            "opp": games["away_team"].values,
            "is_home": 1,
            "pf": games["home_score"].values,
            "pa": games["away_score"].values,
            "pd": games["margin"].values,
            "win": games["home_win"].values,
            "opp_elo_pre": games["away_elo_pre"].values,
        }
    )
    away = pd.DataFrame(
        {
            "game_idx": games.index,
            "season": games["season"].values,
            "week": games["week"].values,
            "gameday": games["gameday"].values,
            "game_id": games["game_id"].values,
            "team": games["away_team"].values,
            "opp": games["home_team"].values,
            "is_home": 0,
            "pf": games["away_score"].values,
            "pa": games["home_score"].values,
            "pd": -games["margin"].values,
            "win": 1.0 - games["home_win"].values,
            "opp_elo_pre": games["home_elo_pre"].values,
        }
    )
    log = pd.concat([home, away], ignore_index=True)
    log = log.sort_values(
        ["team", "season", "week", "gameday", "game_id"], ascending=True
    ).reset_index(drop=True)

    # Opponent-strength-adjusted point differential:
    # Each 25 Elo points above 1500 corresponds to ~1.0 point of opponent quality.
    log["sos_pd"] = log["pd"] + (log["opp_elo_pre"] - 1500.0) / 25.0
    return log


def build_features(
    games_with_elo: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Compute strictly shifted pre-game rolling efficiency & situational features.

    Every rolling feature for game T uses ONLY games strictly before game T
    (via .shift(1) within each team's chronological game log).
    """
    log = _build_team_game_log(games_with_elo)
    grp = log.groupby("team", sort=False)

    log["pd_ewm6"] = grp["pd"].transform(
        lambda s: s.ewm(span=6, min_periods=1).mean().shift(1)
    ).fillna(0.0)
    log["pd_ewm14"] = grp["pd"].transform(
        lambda s: s.ewm(span=14, min_periods=1).mean().shift(1)
    ).fillna(0.0)
    log["pf_ewm8"] = grp["pf"].transform(
        lambda s: s.ewm(span=8, min_periods=1).mean().shift(1)
    ).fillna(22.0)
    log["pa_ewm8"] = grp["pa"].transform(
        lambda s: s.ewm(span=8, min_periods=1).mean().shift(1)
    ).fillna(22.0)
    log["sos_pd_ewm8"] = grp["sos_pd"].transform(
        lambda s: s.ewm(span=8, min_periods=1).mean().shift(1)
    ).fillna(0.0)
    log["win_rate_ewm8"] = grp["win"].transform(
        lambda s: s.ewm(span=8, min_periods=1).mean().shift(1)
    ).fillna(0.5)
    log["pd_ewm3"] = grp["pd"].transform(
        lambda s: s.ewm(span=3, min_periods=1).mean().shift(1)
    ).fillna(0.0)
    log["form"] = log["pd_ewm3"] - log["pd_ewm14"]

    # Current-season expanding point differential with shrinkage (pseudo-count = 4 games at 0)
    season_grp = log.groupby(["team", "season"], sort=False)
    cum_pd = season_grp["pd"].cumsum() - log["pd"]
    cum_n = season_grp.cumcount()
    log["season_pd"] = cum_pd / (cum_n + 4.0)

    stat_cols = [
        "pd_ewm6",
        "pd_ewm14",
        "pf_ewm8",
        "pa_ewm8",
        "sos_pd_ewm8",
        "win_rate_ewm8",
        "form",
        "season_pd",
    ]
    home_stats = (
        log[log["is_home"] == 1]
        .set_index("game_idx")[stat_cols]
        .add_prefix("h_")
    )
    away_stats = (
        log[log["is_home"] == 0]
        .set_index("game_idx")[stat_cols]
        .add_prefix("a_")
    )

    merged = games_with_elo.join(home_stats).join(away_stats)

    feat_df = pd.DataFrame(index=games_with_elo.index)
    feat_df["elo_diff"] = merged["elo_diff"]
    feat_df["elo_prob"] = merged["elo_prob"]

    feat_df["pd_ewm6_diff"] = merged["h_pd_ewm6"] - merged["a_pd_ewm6"]
    feat_df["pd_ewm14_diff"] = merged["h_pd_ewm14"] - merged["a_pd_ewm14"]
    feat_df["pf_ewm8_diff"] = merged["h_pf_ewm8"] - merged["a_pf_ewm8"]
    feat_df["pa_ewm8_diff"] = merged["a_pa_ewm8"] - merged["h_pa_ewm8"]
    feat_df["sos_pd_ewm8_diff"] = merged["h_sos_pd_ewm8"] - merged["a_sos_pd_ewm8"]
    feat_df["win_rate_ewm8_diff"] = merged["h_win_rate_ewm8"] - merged["a_win_rate_ewm8"]
    feat_df["form_diff"] = merged["h_form"] - merged["a_form"]
    feat_df["season_pd_diff"] = merged["h_season_pd"] - merged["a_season_pd"]

    feat_df["rest_diff"] = np.clip(
        merged["home_rest"] - merged["away_rest"], -7.0, 7.0
    )
    feat_df["is_home_field"] = 1.0 - merged["is_neutral"].astype(float)
    feat_df["div_game"] = merged["div_game"].astype(float)
    feat_df["is_playoff"] = merged["is_playoff"].astype(float)
    feat_df["is_dome"] = merged["is_dome"].astype(float)
    feat_df["cold_weather"] = (merged["temp_clean"] < 40.0).astype(float)
    feat_df["high_wind"] = (merged["wind_clean"] >= 15.0).astype(float)
    feat_df["home_bye"] = (merged["home_rest"] >= 12.0).astype(float)
    feat_df["away_bye"] = (merged["away_rest"] >= 12.0).astype(float)

    latest_season = int(log["season"].max())
    latest_team_stats: dict[str, dict[str, float]] = {}
    for team, tdf in log.groupby("team", sort=True):
        tdf_cur = tdf[tdf["season"] == latest_season]
        wins = int((tdf_cur["pd"] > 0).sum())
        losses = int((tdf_cur["pd"] < 0).sum())
        ties = int((tdf_cur["pd"] == 0).sum())
        pd_ewm6 = float(tdf["pd"].ewm(span=6, min_periods=1).mean().iloc[-1])
        pd_ewm14 = float(tdf["pd"].ewm(span=14, min_periods=1).mean().iloc[-1])
        pd_ewm3 = float(tdf["pd"].ewm(span=3, min_periods=1).mean().iloc[-1])
        pf_ewm8 = float(tdf["pf"].ewm(span=8, min_periods=1).mean().iloc[-1])
        pa_ewm8 = float(tdf["pa"].ewm(span=8, min_periods=1).mean().iloc[-1])
        sos_pd_ewm8 = float(tdf["sos_pd"].ewm(span=8, min_periods=1).mean().iloc[-1])
        win_rate_ewm8 = float(tdf["win"].ewm(span=8, min_periods=1).mean().iloc[-1])
        season_pd = float(tdf_cur["pd"].sum() / (len(tdf_cur) + 4.0)) if len(tdf_cur) else 0.0

        latest_team_stats[str(team)] = {
            "pd_ewm6": round(pd_ewm6, 3),
            "pd_ewm14": round(pd_ewm14, 3),
            "pf_ewm8": round(pf_ewm8, 3),
            "pa_ewm8": round(pa_ewm8, 3),
            "sos_pd_ewm8": round(sos_pd_ewm8, 3),
            "win_rate_ewm8": round(win_rate_ewm8, 4),
            "form": round(pd_ewm3 - pd_ewm14, 3),
            "season_pd": round(season_pd, 3),
            "latest_season": latest_season,
            "wins": wins,
            "losses": losses,
            "ties": ties,
        }

    return feat_df, latest_team_stats
