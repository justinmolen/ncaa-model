#!/usr/bin/env python3
"""Walk-forward fitting for k, HCA, and sigma on games_backtest_d1 (no SOS leakage)."""

from __future__ import annotations

import argparse
import math
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from calibration_report import OOSRecord, print_calibration_report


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


def _mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else float('nan')

def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def fit_params_on_history(
    history: list[GameRow],
    k_grid: Iterable[float],
    hca_grid: Iterable[float],
) -> tuple[float, float, float]:
    if len(history) < 30:
        return 12.0, 2.5, 11.0

    team_n: dict[str, int] = defaultdict(int)
    team_oe_sum: dict[str, float] = defaultdict(float)
    team_de_sum: dict[str, float] = defaultdict(float)
    league_oe_sum = 0.0
    league_de_sum = 0.0
    league_n = 0

    samples: list[tuple[float, float, int, float, float, int, float, float, float]] = []

    by_date: dict[str, list[GameRow]] = defaultdict(list)
    for g in history:
        by_date[g.game_date].append(g)

    for d in sorted(by_date):
        day_games = by_date[d]
        lg_oe = (league_oe_sum / league_n) if league_n > 0 else 106.0
        lg_de = (league_de_sum / league_n) if league_n > 0 else 106.0

        for g in day_games:
            n1 = team_n[g.team1]
            n2 = team_n[g.team2]
            oe1 = (team_oe_sum[g.team1] / n1) if n1 > 0 else lg_oe
            de1 = (team_de_sum[g.team1] / n1) if n1 > 0 else lg_de
            oe2 = (team_oe_sum[g.team2] / n2) if n2 > 0 else lg_oe
            de2 = (team_de_sum[g.team2] / n2) if n2 > 0 else lg_de
            tempo = 0.68
            if g.t1_tempo and g.t2_tempo and g.t1_tempo > 0 and g.t2_tempo > 0:
                tempo = 0.5 * (g.t1_tempo + g.t2_tempo) / 100.0
            samples.append(
                (oe1, de1, n1, oe2, de2, n2, hca_sign_for_team1(g.context), g.actual_margin, tempo)
            )

        for g in day_games:
            team_n[g.team1] += 1
            team_oe_sum[g.team1] += g.t1_oe
            team_de_sum[g.team1] += g.t1_de
            team_n[g.team2] += 1
            team_oe_sum[g.team2] += g.t2_oe
            team_de_sum[g.team2] += g.t2_de
            league_oe_sum += g.t1_oe + g.t2_oe
            league_de_sum += g.t1_de + g.t2_de
            league_n += 2

    eval_samples = samples[int(len(samples) * 0.2) :] or samples
    margins = np.array([s[7] for s in eval_samples], dtype=float)
    hca_signs = np.array([s[6] for s in eval_samples], dtype=float)
    oe1_arr = np.array([s[0] for s in eval_samples], dtype=float)
    de1_arr = np.array([s[1] for s in eval_samples], dtype=float)
    n1_arr = np.array([s[2] for s in eval_samples], dtype=float)
    oe2_arr = np.array([s[3] for s in eval_samples], dtype=float)
    de2_arr = np.array([s[4] for s in eval_samples], dtype=float)
    n2_arr = np.array([s[5] for s in eval_samples], dtype=float)

    tempo_arr = np.array([s[8] for s in eval_samples], dtype=float)

    lg_oe_est = float(np.mean(np.concatenate([oe1_arr, oe2_arr])))
    lg_de_est = float(np.mean(np.concatenate([de1_arr, de2_arr])))

    best_loss = float("inf")
    best_k = 12.0
    best_hca = 2.5
    best_sigma = 11.0

    for k in k_grid:
        w1 = n1_arr / (n1_arr + k)
        w2 = n2_arr / (n2_arr + k)
        s_oe1 = w1 * oe1_arr + (1.0 - w1) * lg_oe_est
        s_de1 = w1 * de1_arr + (1.0 - w1) * lg_de_est
        s_oe2 = w2 * oe2_arr + (1.0 - w2) * lg_oe_est
        s_de2 = w2 * de2_arr + (1.0 - w2) * lg_de_est

        base_diff = tempo_arr * ((s_oe1 - s_de1) - (s_oe2 - s_de2))

        for hca in hca_grid:
            pred = base_diff + hca * hca_signs
            resid = margins - pred
            mae = float(np.mean(np.abs(resid)))
            sigma = float(np.clip(np.std(resid, ddof=1), 6.0, 20.0))
            z = resid / sigma
            nll = float(np.mean(0.5 * (z * z) + math.log(sigma * math.sqrt(2.0 * math.pi))))
            score = nll + 0.05 * mae
            if score < best_loss:
                best_loss = score
                best_k = float(k)
                best_hca = float(hca)
                best_sigma = sigma

    return best_k, best_hca, best_sigma


def run_walk_forward(
    games: list[GameRow],
    min_train_games: int = 250,
    refit_every_days: int = 7,
) -> None:
    by_date: dict[str, list[GameRow]] = defaultdict(list)
    for g in games:
        by_date[g.game_date].append(g)
    dates = sorted(by_date)

    team_n: dict[str, int] = defaultdict(int)
    team_oe_sum: dict[str, float] = defaultdict(float)
    team_de_sum: dict[str, float] = defaultdict(float)
    league_oe_sum = 0.0
    league_de_sum = 0.0
    league_n = 0

    history: list[GameRow] = []
    k_grid = [4.0, 8.0, 12.0, 18.0, 25.0, 35.0, 50.0, 75.0]
    hca_grid = [0.0, 2.0, 4.0, 5.5, 7.0, 8.5, 10.0, 11.5, 13.0, 14.5]

    k, hca, sigma = 12.0, 3.0, 11.0
    days_since_refit = refit_every_days

    abs_errors: list[float] = []
    at_errors: list[float] = []
    neutral_errors: list[float] = []
    zero_errors: list[float] = []
    hca_only_errors: list[float] = []
    log_losses: list[float] = []
    briers: list[float] = []
    fit_log: list[tuple[str, int, float, float, float]] = []
    oos_records: list[OOSRecord] = []

    eps = 1e-6
    for d in dates:
        day_games = by_date[d]

        if len(history) >= min_train_games and days_since_refit >= refit_every_days:
            k, hca, sigma = fit_params_on_history(history, k_grid, hca_grid)
            fit_log.append((d, len(history), k, hca, sigma))
            days_since_refit = 0

        if len(history) >= min_train_games:
            lg_oe = (league_oe_sum / league_n) if league_n > 0 else 106.0
            lg_de = (league_de_sum / league_n) if league_n > 0 else 106.0

            for g in day_games:
                n1 = team_n[g.team1]
                n2 = team_n[g.team2]
                raw_oe1 = (team_oe_sum[g.team1] / n1) if n1 > 0 else lg_oe
                raw_de1 = (team_de_sum[g.team1] / n1) if n1 > 0 else lg_de
                raw_oe2 = (team_oe_sum[g.team2] / n2) if n2 > 0 else lg_oe
                raw_de2 = (team_de_sum[g.team2] / n2) if n2 > 0 else lg_de

                w1 = n1 / (n1 + k)
                w2 = n2 / (n2 + k)
                oe1 = w1 * raw_oe1 + (1.0 - w1) * lg_oe
                de1 = w1 * raw_de1 + (1.0 - w1) * lg_de
                oe2 = w2 * raw_oe2 + (1.0 - w2) * lg_oe
                de2 = w2 * raw_de2 + (1.0 - w2) * lg_de

                tempo_factor = 0.68
                if g.t1_tempo and g.t2_tempo and g.t1_tempo > 0 and g.t2_tempo > 0:
                    tempo_factor = 0.5 * (g.t1_tempo + g.t2_tempo) / 100.0

                pred_margin = tempo_factor * ((oe1 - de1) - (oe2 - de2)) + hca * hca_sign_for_team1(
                    g.context
                )
                err = g.actual_margin - pred_margin
                abs_errors.append(abs(err))
                sign_hca = hca_sign_for_team1(g.context)
                if sign_hca == 0.0:
                    neutral_errors.append(abs(err))
                else:
                    at_errors.append(abs(err))
                zero_errors.append(abs(g.actual_margin))
                hca_only_errors.append(abs(g.actual_margin - hca * sign_hca))

                p1 = min(max(norm_cdf(pred_margin / sigma), eps), 1.0 - eps)
                y1 = 1.0 if g.actual_margin > 0 else (0.5 if g.actual_margin == 0 else 0.0)
                if y1 in (0.0, 1.0):
                    log_losses.append(-(y1 * math.log(p1) + (1.0 - y1) * math.log(1.0 - p1)))
                    briers.append((p1 - y1) ** 2)
                oos_records.append(
                    OOSRecord(
                        game_date=g.game_date,
                        context=g.context,
                        pred_margin=pred_margin,
                        actual_margin=g.actual_margin,
                        p1_win=p1,
                        y1_win=y1,
                        market_spread_t1=None,
                    )
                )

        for g in day_games:
            team_n[g.team1] += 1
            team_oe_sum[g.team1] += g.t1_oe
            team_de_sum[g.team1] += g.t1_de
            team_n[g.team2] += 1
            team_oe_sum[g.team2] += g.t2_oe
            team_de_sum[g.team2] += g.t2_de
            league_oe_sum += g.t1_oe + g.t2_oe
            league_de_sum += g.t1_de + g.t2_de
            league_n += 2

        history.extend(day_games)
        days_since_refit += 1

    print(f"Total games: {len(games)} | OOS evaluated: {len(abs_errors)}")
    if abs_errors:
        print(f"OOS Spread MAE:        {np.mean(abs_errors):.3f}")
        print(f"  - 'at' games MAE:    {_mean(at_errors):.3f} (n={len(at_errors)})")
        print(f"  - 'neutral' MAE:     {_mean(neutral_errors):.3f} (n={len(neutral_errors)})")
        print(f"Baseline zero MAE:     {_mean(zero_errors):.3f}")
        print(f"Baseline HCA-only MAE: {_mean(hca_only_errors):.3f}")
        print(f"OOS Win Log-Loss:      {np.mean(log_losses):.4f}")
        print(f"OOS Win Brier:         {np.mean(briers):.4f}")
    print("\nRefit trajectory (date, train_games, k, hca, sigma):")
    for dt, n_tr, fk, fh, fs in fit_log:
        print(f"  {dt}  n={n_tr:4d}  k={fk:4.1f}  hca={fh:3.1f}  sigma={fs:4.2f}")

    print_calibration_report(oos_records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/ncaab.db")
    parser.add_argument("--min-train-games", type=int, default=250)
    parser.add_argument("--refit-every-days", type=int, default=7)
    args = parser.parse_args()

    games = load_games(args.db)
    run_walk_forward(games, args.min_train_games, args.refit_every_days)


if __name__ == "__main__":
    main()
