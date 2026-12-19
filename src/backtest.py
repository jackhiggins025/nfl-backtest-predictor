"""Strict expanding-window walk-forward NFL backtesting engine & JSON exporter."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data import TEAM_METADATA, download_games_data, load_games
from src.elo import EloConfig, run_elo
from src.features import build_features
from src.model import (
    MarketInformedEnsembleModel,
    RegularizedEnsembleModel,
    RollingEfficiencyModel,
)


def compute_classification_metrics(y_win: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Compute Straight-Up accuracy (excluding ties), Brier score, and Log-Loss."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_win, dtype=float)

    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    non_tie = (y == 0.0) | (y == 1.0)
    pred_win = (p[non_tie] >= 0.5).astype(float)
    su_correct = int(np.sum(pred_win == y[non_tie]))
    su_total = int(np.sum(non_tie))
    su_acc = float(su_correct / su_total) if su_total > 0 else 0.0

    return {
        "games": int(len(y)),
        "ties": int(len(y) - su_total),
        "su_correct": su_correct,
        "su_total": su_total,
        "su_accuracy": round(su_acc, 4),
        "brier_score": round(brier, 5),
        "log_loss": round(logloss, 5),
    }


def compute_calibration_bins(
    y_win: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> list[dict[str, Any]]:
    """Compute reliability / calibration curve bins."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(y_win, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        bins.append(
            {
                "bin": f"{int(lo * 100)}-{int(hi * 100)}%",
                "bin_mid": round((lo + hi) / 2.0, 2),
                "count": cnt,
                "mean_pred": round(float(np.mean(p[mask])), 4) if cnt > 0 else None,
                "actual_rate": round(float(np.mean(y[mask])), 4) if cnt > 0 else None,
            }
        )
    return bins


def evaluate_ats_buckets(
    eval_df: pd.DataFrame,
    pred_margin_col: str = "ens_margin",
    thresholds: tuple[float, ...] = (0.0, 1.5, 3.0, 4.5, 6.0),
    vig_risk: float = 1.10,
) -> list[dict[str, Any]]:
    """Evaluate Against-The-Spread performance at -110 odds across edge buckets.

    Convention:
    - vegas_spread > 0 means home team is favored by vegas_spread points.
    - margin = home_score - away_score.
    - edge = pred_margin - vegas_spread:
        - If edge > 0, model likes HOME ATS (wins when margin > vegas_spread).
        - If edge < 0, model likes AWAY ATS (wins when margin < vegas_spread).
        - margin == vegas_spread is a push (0 profit).
    """
    edge = eval_df[pred_margin_col].values - eval_df["vegas_spread"].values
    margin = eval_df["margin"].values
    spread = eval_df["vegas_spread"].values

    results: list[dict[str, Any]] = []
    for thr in thresholds:
        mask = np.abs(edge) >= thr if thr > 0 else np.abs(edge) > 0
        e_sub = edge[mask]
        m_sub = margin[mask]
        s_sub = spread[mask]

        pick_home = e_sub > 0
        home_cover = m_sub > s_sub
        away_cover = m_sub < s_sub
        pushes = m_sub == s_sub

        wins = int(np.sum((pick_home & home_cover) | (~pick_home & away_cover)))
        losses = int(np.sum((pick_home & away_cover) | (~pick_home & home_cover)))
        push_cnt = int(np.sum(pushes))
        decided = wins + losses

        profit_units = wins * 1.0 - losses * vig_risk
        risked_units = decided * vig_risk
        roi = float(profit_units / risked_units) if risked_units > 0 else 0.0
        win_rate = float(wins / decided) if decided > 0 else 0.0

        bankroll = 100.0
        b_odds = 1.0 / vig_risk
        for w_flag, l_flag, abs_e in zip(
            (pick_home & home_cover) | (~pick_home & away_cover),
            (pick_home & away_cover) | (~pick_home & home_cover),
            np.abs(e_sub),
        ):
            p_est = min(0.60, 0.50 + 0.015 * abs_e)
            q_est = 1.0 - p_est
            full_kelly = max(0.0, (b_odds * p_est - q_est) / b_odds)
            stake_frac = min(0.03, 0.25 * full_kelly)
            stake = bankroll * stake_frac
            if w_flag:
                bankroll += stake * b_odds
            elif l_flag:
                bankroll -= stake

        label = "All Games (>0 pts)" if thr == 0 else f"Edge >= {thr:.1f} pts"
        results.append(
            {
                "bucket": label,
                "min_edge": thr,
                "bets": int(len(e_sub)),
                "wins": wins,
                "losses": losses,
                "pushes": push_cnt,
                "win_rate": round(win_rate, 4),
                "flat_profit_units": round(float(profit_units), 2),
                "flat_roi": round(roi, 4),
                "kelly_final_bankroll": round(float(bankroll), 2),
                "kelly_return_pct": round(float((bankroll - 100.0) / 100.0), 4),
            }
        )
    return results


def build_cumulative_bankroll_curve(
    eval_df: pd.DataFrame,
    pred_margin_col: str = "ens_margin",
    min_edge: float = 3.0,
    vig_risk: float = 1.10,
) -> list[dict[str, Any]]:
    """Build season-by-season cumulative flat-bet ATS profit curve for a given edge threshold."""
    edge = eval_df[pred_margin_col].values - eval_df["vegas_spread"].values
    margin = eval_df["margin"].values
    spread = eval_df["vegas_spread"].values
    seasons = eval_df["season"].values

    curve: list[dict[str, Any]] = []
    cum_profit = 0.0
    cum_bets = 0
    for s in sorted(np.unique(seasons)):
        sm = (seasons == s) & (np.abs(edge) >= min_edge)
        e_sub, m_sub, s_sub = edge[sm], margin[sm], spread[sm]
        pick_home = e_sub > 0
        wins = int(np.sum((pick_home & (m_sub > s_sub)) | (~pick_home & (m_sub < s_sub))))
        losses = int(np.sum((pick_home & (m_sub < s_sub)) | (~pick_home & (m_sub > s_sub))))
        season_profit = wins * 1.0 - losses * vig_risk
        cum_profit += season_profit
        cum_bets += wins + losses
        curve.append(
            {
                "season": int(s),
                "wins": wins,
                "losses": losses,
                "season_profit_units": round(float(season_profit), 2),
                "cumulative_profit_units": round(float(cum_profit), 2),
                "cumulative_bets": int(cum_bets),
            }
        )
    return curve


def run_walk_forward_backtest(
    csv_path: str | Path = "data/games.csv",
    warmup_start: int = 2006,
    eval_start: int = 2010,
    eval_end: int = 2025,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Execute strict expanding-window walk-forward backtest with zero data leakage."""
    games = load_games(csv_path, min_season=warmup_start, completed_only=True)
    elo_config = EloConfig()
    elo_df, latest_elo_ratings = run_elo(games, config=elo_config)
    games_full = pd.concat([games, elo_df], axis=1)
    feat_df, latest_team_stats = build_features(games_full)

    eval_chunks: list[pd.DataFrame] = []
    oos_history_pure: list[np.ndarray] = []
    oos_history_vegas_p: list[np.ndarray] = []
    oos_history_vegas_s: list[np.ndarray] = []
    oos_history_y: list[np.ndarray] = []

    for season in range(eval_start, eval_end + 1):
        train_mask = games_full["season"] < season
        test_mask = games_full["season"] == season
        if int(test_mask.sum()) == 0:
            continue

        X_train = feat_df.loc[train_mask]
        y_train_win = games_full.loc[train_mask, "home_win"].values
        y_train_margin = games_full.loc[train_mask, "margin"].values

        X_test = feat_df.loc[test_mask]
        test_games = games_full.loc[test_mask].copy()

        # Model 2: Rolling Efficiency + Situational
        m_roll = RollingEfficiencyModel().fit(X_train, y_train_win, y_train_margin)
        roll_prob, roll_margin = m_roll.predict(X_test)

        # Model 3: Regularized Pure Ensemble (zero Vegas input)
        m_ens = RegularizedEnsembleModel().fit(X_train, y_train_win, y_train_margin)
        ens_prob, ens_margin = m_ens.predict(
            X_test,
            elo_prob=test_games["elo_prob"].values,
            elo_spread=test_games["elo_spread"].values,
        )

        # Model 4: Market-Informed Ensemble (trained strictly on prior seasons' OOS pure probs)
        if len(oos_history_pure) >= 1:
            m_mkt = MarketInformedEnsembleModel().fit(
                np.concatenate(oos_history_pure),
                np.concatenate(oos_history_vegas_p),
                np.concatenate(oos_history_vegas_s),
                np.concatenate(oos_history_y),
            )
            mkt_prob = m_mkt.predict(
                ens_prob,
                test_games["vegas_home_prob"].values,
                test_games["vegas_spread"].values,
            )
        else:
            m_mkt = MarketInformedEnsembleModel().fit(
                games_full.loc[train_mask, "elo_prob"].values,
                games_full.loc[train_mask, "vegas_home_prob"].values,
                games_full.loc[train_mask, "vegas_spread"].values,
                y_train_win,
            )
            mkt_prob = m_mkt.predict(
                ens_prob,
                test_games["vegas_home_prob"].values,
                test_games["vegas_spread"].values,
            )

        oos_history_pure.append(ens_prob)
        oos_history_vegas_p.append(test_games["vegas_home_prob"].values)
        oos_history_vegas_s.append(test_games["vegas_spread"].values)
        oos_history_y.append(test_games["home_win"].values)

        test_games["roll_prob"] = roll_prob
        test_games["roll_margin"] = roll_margin
        test_games["ens_prob"] = ens_prob
        test_games["ens_margin"] = ens_margin
        test_games["mkt_prob"] = mkt_prob
        eval_chunks.append(test_games)

    eval_df = pd.concat(eval_chunks, ignore_index=True)

    # Fit final production ensemble on ALL completed games for live Matchup Predictor export
    final_ens = RegularizedEnsembleModel().fit(
        feat_df,
        games_full["home_win"].values,
        games_full["margin"].values,
    )

    y_all = eval_df["home_win"].values
    overall_models = {
        "elo": {
            "label": "Dynamic NFL Elo",
            **compute_classification_metrics(y_all, eval_df["elo_prob"].values),
            "mae_margin": round(
                float(np.mean(np.abs(eval_df["elo_spread"].values - eval_df["margin"].values))), 3
            ),
        },
        "rolling": {
            "label": "Rolling Efficiency + Situational",
            **compute_classification_metrics(y_all, eval_df["roll_prob"].values),
            "mae_margin": round(
                float(np.mean(np.abs(eval_df["roll_margin"].values - eval_df["margin"].values))), 3
            ),
        },
        "ensemble": {
            "label": "Regularized Ensemble (Pure Model)",
            **compute_classification_metrics(y_all, eval_df["ens_prob"].values),
            "mae_margin": round(
                float(np.mean(np.abs(eval_df["ens_margin"].values - eval_df["margin"].values))), 3
            ),
        },
        "market_informed": {
            "label": "Market-Informed Ensemble",
            **compute_classification_metrics(y_all, eval_df["mkt_prob"].values),
        },
        "vegas": {
            "label": "Vegas Closing Line",
            **compute_classification_metrics(y_all, eval_df["vegas_home_prob"].values),
            "mae_margin": round(
                float(np.mean(np.abs(eval_df["vegas_spread"].values - eval_df["margin"].values))), 3
            ),
        },
    }

    season_rows: list[dict[str, Any]] = []
    for s, sdf in eval_df.groupby("season", sort=True):
        ys = sdf["home_win"].values
        season_rows.append(
            {
                "season": int(s),
                "games": int(len(sdf)),
                "elo_acc": compute_classification_metrics(ys, sdf["elo_prob"].values)["su_accuracy"],
                "roll_acc": compute_classification_metrics(ys, sdf["roll_prob"].values)["su_accuracy"],
                "ens_acc": compute_classification_metrics(ys, sdf["ens_prob"].values)["su_accuracy"],
                "mkt_acc": compute_classification_metrics(ys, sdf["mkt_prob"].values)["su_accuracy"],
                "vegas_acc": compute_classification_metrics(ys, sdf["vegas_home_prob"].values)["su_accuracy"],
                "elo_brier": compute_classification_metrics(ys, sdf["elo_prob"].values)["brier_score"],
                "ens_brier": compute_classification_metrics(ys, sdf["ens_prob"].values)["brier_score"],
                "mkt_brier": compute_classification_metrics(ys, sdf["mkt_prob"].values)["brier_score"],
                "vegas_brier": compute_classification_metrics(ys, sdf["vegas_home_prob"].values)["brier_score"],
            }
        )

    calibration = {
        "ensemble": compute_calibration_bins(y_all, eval_df["ens_prob"].values),
        "elo": compute_calibration_bins(y_all, eval_df["elo_prob"].values),
        "vegas": compute_calibration_bins(y_all, eval_df["vegas_home_prob"].values),
    }

    ats_buckets = evaluate_ats_buckets(eval_df, pred_margin_col="ens_margin")
    ats_buckets_elo = evaluate_ats_buckets(eval_df, pred_margin_col="elo_spread")
    bankroll_curve_3pt = build_cumulative_bankroll_curve(
        eval_df, pred_margin_col="ens_margin", min_edge=3.0
    )
    bankroll_curve_1_5pt = build_cumulative_bankroll_curve(
        eval_df, pred_margin_col="ens_margin", min_edge=1.5
    )

    backtest_payload: dict[str, Any] = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "data_source": "nflverse/nfldata games.csv",
            "warmup_seasons": f"{warmup_start}-{eval_start - 1}",
            "eval_seasons": f"{eval_start}-{eval_end}",
            "eval_start": eval_start,
            "eval_end": eval_end,
            "total_eval_games": int(len(eval_df)),
            "latest_data_season": int(games_full["season"].max()),
            "latest_data_date": str(games_full["gameday"].max().date()),
            "validation_scheme": "Expanding-window walk-forward (train strictly on seasons < S, predict season S out-of-sample)",
        },
        "models": overall_models,
        "seasons": season_rows,
        "calibration": calibration,
        "ats_buckets_ensemble": ats_buckets,
        "ats_buckets_elo": ats_buckets_elo,
        "bankroll_curve_edge_3pt": bankroll_curve_3pt,
        "bankroll_curve_edge_1_5pt": bankroll_curve_1_5pt,
    }

    teams_list: list[dict[str, Any]] = []
    for abbr in sorted(TEAM_METADATA.keys()):
        meta = TEAM_METADATA[abbr]
        stats = latest_team_stats.get(abbr, {})
        teams_list.append(
            {
                "abbr": abbr,
                "name": meta["name"],
                "conf": meta["conf"],
                "div": meta["div"],
                "color": meta["color"],
                "elo": round(float(latest_elo_ratings.get(abbr, 1500.0)), 1),
                **stats,
            }
        )
    teams_list.sort(key=lambda t: t["elo"], reverse=True)
    for rank, t in enumerate(teams_list, start=1):
        t["elo_rank"] = rank

    team_ratings_payload: dict[str, Any] = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "as_of_date": str(games_full["gameday"].max().date()),
            "latest_season": int(games_full["season"].max()),
            "games_in_latest_season": int((games_full["season"] == games_full["season"].max()).sum()),
        },
        "elo_config": {
            "hfa_elo": elo_config.hfa_elo,
            "rest_elo_per_day": elo_config.rest_elo_per_day,
            "rest_diff_cap": elo_config.rest_diff_cap,
            "playoff_mult": elo_config.playoff_mult,
            "elo_per_point": elo_config.elo_per_point,
        },
        "linear_ensemble": final_ens.export_linear_params(),
        "teams": teams_list,
    }

    return eval_df, backtest_payload, team_ratings_payload


def export_backtest_artifacts(
    csv_path: str | Path = "data/games.csv",
    out_dir: str | Path = "docs/data",
    warmup_start: int = 2006,
    eval_start: int = 2010,
    eval_end: int = 2025,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full walk-forward backtest and write JSON artifacts to out_dir."""
    download_games_data(csv_path)
    _, backtest_payload, team_ratings_payload = run_walk_forward_backtest(
        csv_path=csv_path,
        warmup_start=warmup_start,
        eval_start=eval_start,
        eval_end=eval_end,
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "backtest_results.json").write_text(
        json.dumps(backtest_payload, indent=2), encoding="utf-8"
    )
    (out / "team_ratings.json").write_text(
        json.dumps(team_ratings_payload, indent=2), encoding="utf-8"
    )
    return backtest_payload, team_ratings_payload


if __name__ == "__main__":
    bt, tr = export_backtest_artifacts()
    print(f"Walk-forward backtest complete ({bt['meta']['eval_seasons']}, {bt['meta']['total_eval_games']} games):")
    for key, m in bt["models"].items():
        print(
            f"  {m['label']:<36} | SU: {m['su_accuracy']*100:5.2f}% | "
            f"Brier: {m['brier_score']:.5f} | LogLoss: {m['log_loss']:.5f}"
        )
    print("\nATS Edge Buckets (Pure Regularized Ensemble vs Vegas Closing Spread, -110 odds):")
    for b in bt["ats_buckets_ensemble"]:
        print(
            f"  {b['bucket']:<20} | {b['wins']}-{b['losses']}-{b['pushes']} "
            f"({b['win_rate']*100:5.2f}%) | Flat: {b['flat_profit_units']:+6.2f}u "
            f"(ROI {b['flat_roi']*100:+5.2f}%) | Q-Kelly: {b['kelly_final_bankroll']:6.2f}"
        )
    print(f"\nTop 5 Current Teams (as of {tr['meta']['as_of_date']}):")
    for t in tr["teams"][:5]:
        print(f"  #{t['elo_rank']} {t['abbr']} ({t['name']}): Elo {t['elo']} | {t['wins']}-{t['losses']}-{t['ties']}")
