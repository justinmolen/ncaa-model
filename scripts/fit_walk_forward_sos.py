#!/usr/bin/env python3
"""Walk-forward walk/fit comparing raw averages vs iterative SOS-deconvolved OE/DE."""

from __future__ import annotations

import argparse
import math
import sqlite3
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GameRow:
    game_key: str
    game_date: str
    context: str
    team1: str
    t1_oe: float
    t1_de: float
    t1_tempo: float | None
    team2: str
    t2_oe: float
    t2_de: float
    t2_tempo: float | None
    actual_margin: float
    actual_total: float


def load_games(db_path: str) -> list[GameRow]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            """
            SELECT
                game_key,
                game_date,
                COALESCE(context, ''),
                team1,
                t1_oe,
                t1_de,
                t1_tempo,
                team2,
                t2_oe,
                t2_de,
                t2_tempo,
                actual_margin,
                actual_total
            FROM games_backtest_d1
            WHERE game_date IS NOT NULL
              AND team1 IS NOT NULL
              AND team2 IS NOT NULL
              AND t1_oe IS NOT NULL
              AND t1_de IS NOT NULL
              AND t2_oe IS NOT NULL
              AND t2_de IS NOT NULL
              AND actual_margin IS NOT NULL
              AND actual_total IS NOT NULL
            ORDER BY game_date ASC, game_key ASC
            """
        ).fetchall()
    finally:
        conn.close()
    return [GameRow(*r) for r in rows]


def hca_sign_for_team1(context: str) -> float:
    ctx = f" {context.lower()} "
    if " vs. " in ctx or " vs " in ctx or " neutral " in ctx:
        return 0.0
    if " at " in ctx:
        return -1.0
    return 0.0


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def solve_sos_ratings(
    history: list[GameRow],
    k_ridge: float = 12.0,
    n_iter: int = 12,
    damping: float = 0.7,
) -> tuple[dict[str, tuple[float, float]], float, float]:
    """Iterative ridge-regularized SOS deconvolution strictly on `history`.

    Model for game (t1, t2):
      t1_oe ~ lg_oe + (oe[t1] - lg_oe) - (de[t2] - lg_de)
      t1_de ~ lg_de + (de[t1] - lg_de) - (oe[t2] - lg_oe)
    """
    if not history:
        return {}, 106.0, 106.0

    lg_oe = float(np.mean([0.5 * (g.t1_oe + g.t2_oe) for g in history]))
    lg_de = float(np.mean([0.5 * (g.t1_de + g.t2_de) for g in history]))

    teams: set[str] = set()
    counts: dict[str, int] = defaultdict(int)
    for g in history:
        teams.add(g.team1)
        teams.add(g.team2)
        counts[g.team1] += 1
        counts[g.team2] += 1

    oe: dict[str, float] = {t: lg_oe for t in teams}
    de: dict[str, float] = {t: lg_de for t in teams}

    for _ in range(n_iter):
        oe_num: dict[str, float] = defaultdict(float)
        oe_den: dict[str, float] = defaultdict(float)
        de_num: dict[str, float] = defaultdict(float)
        de_den: dict[str, float] = defaultdict(float)

        for g in history:
            # Team 1 offense vs Team 2 defense; Team 1 defense vs Team 2 offense
            obs_oe1 = g.t1_oe + (de[g.team2] - lg_de)
            obs_de1 = g.t1_de + (oe[g.team2] - lg_oe)
            oe_num[g.team1] += obs_oe1
            oe_den[g.team1] += 1.0
            de_num[g.team1] += obs_de1
            de_den[g.team1] += 1.0

            # Team 2 offense vs Team 1 defense; Team 2 defense vs Team 1 offense
            obs_oe2 = g.t2_oe + (de[g.team1] - lg_de)
            obs_de2 = g.t2_de + (oe[g.team1] - lg_oe)
            oe_num[g.team2] += obs_oe2
            oe_den[g.team2] += 1.0
            de_num[g.team2] += obs_de2
            de_den[g.team2] += 1.0

        next_oe: dict[str, float] = {}
        next_de: dict[str, float] = {}
        for t in teams:
            n_t = oe_den[t]
            target_oe = (oe_num[t] + k_ridge * lg_oe) / (n_t + k_ridge)
            target_de = (de_num[t] + k_ridge * lg_de) / (n_t + k_ridge)
            next_oe[t] = damping * target_oe + (1.0 - damping) * oe[t]
            next_de[t] = damping * target_de + (1.0 - damping) * de[t]

        # Re-center around (lg_oe, lg_de) to prevent drift
        mean_oe = float(np.mean(list(next_oe.values())))
        mean_de = float(np.mean(list(next_de.values())))
        oe = {t: v - mean_oe + lg_oe for t, v in next_oe.items()}
        de = {t: v - mean_de + lg_de for t, v in next_de.items()}

    ratings = {t: (oe[t], de[t]) for t in teams}
    return ratings, lg_oe, lg_de


def fit_sos_params(
    history: list[GameRow],
    k_grid: list[float],
    hca_grid: list[float],
) -> tuple[float, float, float]:
    """Select (k_ridge, hca, sigma) using expanding prior blocks inside history."""
    if len(history) < 300:
        return 12.0, 4.0, 12.5

    by_date: dict[str, list[GameRow]] = defaultdict(list)
    for g in history:
        by_date[g.game_date].append(g)
    dates = sorted(by_date)
    split_idx = max(1, int(len(dates) * 0.6))

    # Build one-pass eval set from second 40% of history dates using ratings from first 60%+
    eval_rows: list[tuple[GameRow, dict[str, tuple[float, float]], float, float]] = []
    for i in range(split_idx, len(dates)):
        prefix = [g for d in dates[:i] for g in by_date[d]]
        if len(prefix) < 150:
            continue
        # Cache base ratings at k=12 for candidate evaluation
        ratings_base, lg_oe, lg_de = solve_sos_ratings(prefix, k_ridge=12.0, n_iter=8)
        for g in by_date[dates[i]]:
            eval_rows.append((g, ratings_base, lg_oe, lg_de))

    if len(eval_rows) < 50:
        return 12.0, 4.0, 12.5

    margins = np.array([r[0].actual_margin for r in eval_rows], dtype=float)
    hca_signs = np.array([hca_sign_for_team1(r[0].context) for r in eval_rows], dtype=float)
    tempos = np.array(
        [
            0.5 * (r[0].t1_tempo + r[0].t2_tempo) / 100.0
            if (r[0].t1_tempo and r[0].t2_tempo and r[0].t1_tempo > 0 and r[0].t2_tempo > 0)
            else 0.68
            for r in eval_rows
        ],
        dtype=float,
    )

    best_score = float("inf")
    best_k, best_hca, best_sigma = 12.0, 4.0, 12.0

    for k in k_grid:
        # Re-solve at each candidate k on final prefix for rating-shrinkage sensitivity
        ratings_k, lg_oe, lg_de = solve_sos_ratings(history, k_ridge=k, n_iter=10)
        diffs = []
        for g, _, _, _ in eval_rows:
            oe1, de1 = ratings_k.get(g.team1, (lg_oe, lg_de))
            oe2, de2 = ratings_k.get(g.team2, (lg_oe, lg_de))
            diffs.append((oe1 - de1) - (oe2 - de2))
        base_diff = tempos * np.array(diffs, dtype=float)

        for hca in hca_grid:
            pred = base_diff + hca * hca_signs
            resid = margins - pred
            mae = float(np.mean(np.abs(resid)))
            sigma = float(np.clip(np.std(resid, ddof=1), 7.0, 18.0))
            z = resid / sigma
            nll = float(np.mean(0.5 * (z * z) + math.log(sigma * math.sqrt(2.0 * math.pi))))
            score = nll + 0.03 * mae
            if score < best_score:
                best_score = score
                best_k = float(k)
                best_hca = float(hca)
                best_sigma = sigma

    return best_k, best_hca, best_sigma


def run_walk_forward_sos(
    games: list[GameRow],
    min_train_games: int = 250,
    refit_every_days: int = 7,
) -> None:
    by_date: dict[str, list[GameRow]] = defaultdict(list)
    for g in games:
        by_date[g.game_date].append(g)
    dates = sorted(by_date)

    k_grid = [4.0, 8.0, 12.0, 18.0, 25.0, 35.0, 50.0]
    hca_grid = [0.0, 2.0, 3.5, 5.0, 6.5, 8.0, 10.0, 12.0]

    history: list[GameRow] = []
    days_since_refit = refit_every_days
    k_ridge, hca, sigma = 12.0, 4.0, 12.0

    abs_errors: list[float] = []
    at_errors: list[float] = []
    neutral_errors: list[float] = []
    log_losses: list[float] = []
    briers: list[float] = []
    fit_log: list[tuple[str, int, float, float, float]] = []

    eps = 1e-6
    for d in dates:
        day_games = by_date[d]

        if len(history) >= min_train_games:
            if days_since_refit >= refit_every_days:
                k_ridge, hca, sigma = fit_sos_params(history, k_grid, hca_grid)
                fit_log.append((d, len(history), k_ridge, hca, sigma))
                days_since_refit = 0

            ratings, lg_oe, lg_de = solve_sos_ratings(history, k_ridge=k_ridge, n_iter=12)

            for g in day_games:
                oe1, de1 = ratings.get(g.team1, (lg_oe, lg_de))
                oe2, de2 = ratings.get(g.team2, (lg_oe, lg_de))

                tempo_factor = 0.68
                if g.t1_tempo and g.t2_tempo and g.t1_tempo > 0 and g.t2_tempo > 0:
                    tempo_factor = 0.5 * (g.t1_tempo + g.t2_tempo) / 100.0

                sign_hca = hca_sign_for_team1(g.context)
                pred_margin = tempo_factor * ((oe1 - de1) - (oe2 - de2)) + hca * sign_hca
                err = g.actual_margin - pred_margin
                abs_errors.append(abs(err))
                if sign_hca == 0.0:
                    neutral_errors.append(abs(err))
                else:
                    at_errors.append(abs(err))

                p1 = min(max(norm_cdf(pred_margin / sigma), eps), 1.0 - eps)
                y1 = 1.0 if g.actual_margin > 0 else (0.5 if g.actual_margin == 0 else 0.0)
                if y1 in (0.0, 1.0):
                    log_losses.append(-(y1 * math.log(p1) + (1.0 - y1) * math.log(1.0 - p1)))
                    briers.append((p1 - y1) ** 2)

        history.extend(day_games)
        days_since_refit += 1

    print(f"SOS OOS evaluated:     {len(abs_errors)} / {len(games)}")
    if abs_errors:
        print(f"SOS Spread MAE:        {np.mean(abs_errors):.3f}")
        if at_errors:
            print(f"  - 'at' games MAE:    {np.mean(at_errors):.3f} (n={len(at_errors)})")
        if neutral_errors:
            print(f"  - 'neutral' MAE:     {np.mean(neutral_errors):.3f} (n={len(neutral_errors)})")
        print(f"SOS Win Log-Loss:      {np.mean(log_losses):.4f}")
        print(f"SOS Win Brier:         {np.mean(briers):.4f}")

    print("\nSOS refit trajectory (date, train_games, k_ridge, hca, sigma):")
    for dt, n_tr, kr, fh, fs in fit_log:
        print(f"  {dt}  n={n_tr:4d}  k={kr:4.1f}  hca={fh:4.1f}  sigma={fs:5.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/ncaab.db")
    parser.add_argument("--min-train-games", type=int, default=250)
    parser.add_argument("--refit-every-days", type=int, default=7)
    args = parser.parse_args()

    games = load_games(args.db)
    run_walk_forward_sos(games, args.min_train_games, args.refit_every_days)


if __name__ == "__main__":
    main()
