"""Data loading, franchise normalization, and market implied probability utilities."""

from __future__ import annotations

import math
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

NFLVERSE_GAMES_URL = (
    "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
)

# Normalize relocated franchises so Elo & rolling stats stay continuous.
TEAM_NORMALIZATION: dict[str, str] = {
    "STL": "LA",
    "SD": "LAC",
    "OAK": "LV",
}

TEAM_METADATA: dict[str, dict[str, str]] = {
    "ARI": {"name": "Arizona Cardinals", "conf": "NFC", "div": "NFC West", "color": "#97233F"},
    "ATL": {"name": "Atlanta Falcons", "conf": "NFC", "div": "NFC South", "color": "#A71930"},
    "BAL": {"name": "Baltimore Ravens", "conf": "AFC", "div": "AFC North", "color": "#241773"},
    "BUF": {"name": "Buffalo Bills", "conf": "AFC", "div": "AFC East", "color": "#00338D"},
    "CAR": {"name": "Carolina Panthers", "conf": "NFC", "div": "NFC South", "color": "#0085CA"},
    "CHI": {"name": "Chicago Bears", "conf": "NFC", "div": "NFC North", "color": "#0B162A"},
    "CIN": {"name": "Cincinnati Bengals", "conf": "AFC", "div": "AFC North", "color": "#FB4F14"},
    "CLE": {"name": "Cleveland Browns", "conf": "AFC", "div": "AFC North", "color": "#FF3C00"},
    "DAL": {"name": "Dallas Cowboys", "conf": "NFC", "div": "NFC East", "color": "#041E42"},
    "DEN": {"name": "Denver Broncos", "conf": "AFC", "div": "AFC West", "color": "#FB4F14"},
    "DET": {"name": "Detroit Lions", "conf": "NFC", "div": "NFC North", "color": "#0076B6"},
    "GB":  {"name": "Green Bay Packers", "conf": "NFC", "div": "NFC North", "color": "#203731"},
    "HOU": {"name": "Houston Texans", "conf": "AFC", "div": "AFC South", "color": "#03202F"},
    "IND": {"name": "Indianapolis Colts", "conf": "AFC", "div": "AFC South", "color": "#002C5F"},
    "JAX": {"name": "Jacksonville Jaguars", "conf": "AFC", "div": "AFC South", "color": "#006778"},
    "KC":  {"name": "Kansas City Chiefs", "conf": "AFC", "div": "AFC West", "color": "#E31837"},
    "LA":  {"name": "Los Angeles Rams", "conf": "NFC", "div": "NFC West", "color": "#003594"},
    "LAC": {"name": "Los Angeles Chargers", "conf": "AFC", "div": "AFC West", "color": "#0080C6"},
    "LV":  {"name": "Las Vegas Raiders", "conf": "AFC", "div": "AFC West", "color": "#A5ACAF"},
    "MIA": {"name": "Miami Dolphins", "conf": "AFC", "div": "AFC East", "color": "#008E97"},
    "MIN": {"name": "Minnesota Vikings", "conf": "NFC", "div": "NFC North", "color": "#4F2683"},
    "NE":  {"name": "New England Patriots", "conf": "AFC", "div": "AFC East", "color": "#002244"},
    "NO":  {"name": "New Orleans Saints", "conf": "NFC", "div": "NFC South", "color": "#D3BC8D"},
    "NYG": {"name": "New York Giants", "conf": "NFC", "div": "NFC East", "color": "#0B2265"},
    "NYJ": {"name": "New York Jets", "conf": "AFC", "div": "AFC East", "color": "#125740"},
    "PHI": {"name": "Philadelphia Eagles", "conf": "NFC", "div": "NFC East", "color": "#004C54"},
    "PIT": {"name": "Pittsburgh Steelers", "conf": "AFC", "div": "AFC North", "color": "#FFB612"},
    "SEA": {"name": "Seattle Seahawks", "conf": "NFC", "div": "NFC West", "color": "#69BE28"},
    "SF":  {"name": "San Francisco 49ers", "conf": "NFC", "div": "NFC West", "color": "#AA0000"},
    "TB":  {"name": "Tampa Bay Buccaneers", "conf": "NFC", "div": "NFC South", "color": "#D50A0A"},
    "TEN": {"name": "Tennessee Titans", "conf": "AFC", "div": "AFC South", "color": "#4B92DB"},
    "WAS": {"name": "Washington Commanders", "conf": "NFC", "div": "NFC East", "color": "#5A1414"},
}


def download_games_data(
    dest_path: str | Path = "data/games.csv",
    url: str = NFLVERSE_GAMES_URL,
    force: bool = False,
) -> Path:
    """Download historical NFL games CSV from nflverse if not present."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if force or not dest.exists() or dest.stat().st_size == 0:
        urllib.request.urlretrieve(url, dest)
    return dest


def moneyline_to_raw_prob(ml: float) -> float:
    """Convert American moneyline odds to raw (vig-included) implied probability."""
    if pd.isna(ml) or ml == 0:
        return np.nan
    if ml < 0:
        return (-ml) / (-ml + 100.0)
    return 100.0 / (ml + 100.0)


def devig_moneyline_pair(home_ml: float, away_ml: float) -> float:
    """Return de-vigged home win probability from home/away American moneylines."""
    p_h = moneyline_to_raw_prob(home_ml)
    p_a = moneyline_to_raw_prob(away_ml)
    if pd.isna(p_h) or pd.isna(p_a) or (p_h + p_a) <= 0:
        return np.nan
    return float(p_h / (p_h + p_a))


def spread_to_win_prob(spread_line: float, scale: float = 13.45) -> float:
    """Convert home-favored spread_line (positive = home favored) to win probability.

    Uses a normal CDF approximation with NFL closing-spread residual std ~13.45 pts.
    """
    if pd.isna(spread_line):
        return 0.5
    z = float(spread_line) / (scale * math.sqrt(2.0))
    return 0.5 * (1.0 + math.erf(z))


def load_games(
    csv_path: str | Path = "data/games.csv",
    min_season: int = 2006,
    max_season: Optional[int] = None,
    completed_only: bool = True,
) -> pd.DataFrame:
    """Load, normalize, and chronologically sort nflverse games data.

    In nflverse games.csv, positive spread_line means the HOME team is favored
    by spread_line points, and result = home_score - away_score.
    """
    df = pd.read_csv(csv_path)

    df["home_team"] = df["home_team"].replace(TEAM_NORMALIZATION)
    df["away_team"] = df["away_team"].replace(TEAM_NORMALIZATION)

    df = df[df["season"] >= min_season].copy()
    if max_season is not None:
        df = df[df["season"] <= max_season].copy()

    if completed_only:
        df = df[df["home_score"].notna() & df["away_score"].notna()].copy()

    df["gameday"] = pd.to_datetime(df["gameday"], errors="coerce")
    df = df.sort_values(
        ["season", "week", "gameday", "game_id"], ascending=True
    ).reset_index(drop=True)

    df["home_score"] = df["home_score"].astype(float)
    df["away_score"] = df["away_score"].astype(float)
    df["margin"] = df["home_score"] - df["away_score"]
    df["is_tie"] = (df["margin"] == 0).astype(int)
    df["home_win"] = np.where(
        df["margin"] > 0, 1.0, np.where(df["margin"] < 0, 0.0, 0.5)
    )

    df["is_neutral"] = (df["location"].fillna("Home") == "Neutral").astype(int)
    df["is_playoff"] = (df["game_type"].fillna("REG") != "REG").astype(int)
    df["div_game"] = df["div_game"].fillna(0).astype(int)
    df["home_rest"] = df["home_rest"].fillna(7).astype(float)
    df["away_rest"] = df["away_rest"].fillna(7).astype(float)

    roof = df["roof"].fillna("outdoors").str.lower()
    df["is_dome"] = roof.isin(["dome", "closed"]).astype(int)
    df["temp_clean"] = np.where(
        df["is_dome"] == 1, 70.0, df["temp"].fillna(60.0).astype(float)
    )
    df["wind_clean"] = np.where(
        df["is_dome"] == 1, 0.0, df["wind"].fillna(7.0).astype(float)
    )

    # Closing spread (positive = home favored) & de-vigged Vegas win probability
    df["vegas_spread"] = df["spread_line"].astype(float)
    vegas_ml_prob = [
        devig_moneyline_pair(h, a)
        for h, a in zip(df["home_moneyline"], df["away_moneyline"])
    ]
    vegas_spread_prob = [spread_to_win_prob(s) for s in df["vegas_spread"]]
    df["vegas_home_prob"] = np.where(
        pd.notna(vegas_ml_prob), vegas_ml_prob, vegas_spread_prob
    )

    return df
