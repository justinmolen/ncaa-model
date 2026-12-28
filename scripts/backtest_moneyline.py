"""Chronological backtest for captured NCAAB moneyline odds.

This evaluates the latest h2h snapshot captured before tip, paired with the
latest spread snapshot captured before tip from the same book. It joins game
outcomes from games_backtest_d1 by team pair and date.

Run:
    python scripts/backtest_moneyline.py
    python scripts/backtest_moneyline.py --close-spread-max 4.5 --min-edge-pp 2
"""
from __future__ import annotations

import argparse
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DB = Path("data/ncaab.db")
HALF_LIFE_DAYS = 14.0
DEFAULT_SIGMA = 11.0
DEFAULT_CLOSE_SPREAD_MAX = 6.5
DEFAULT_MIN_EDGE_PP = 2.0
DEFAULT_MIN_EV_PCT = 0.0


def american_prob(price: float) -> float:
    price = float(price)
    if price == 0:
        return float("nan")
    return 100.0 / (price + 100.0) if price > 0 else -price / (-price + 100.0)


def decimal_odds(price: float) -> float:
    price = float(price)
    if price == 0:
        return float("nan")
    return 1.0 + price / 100.0 if price > 0 else 1.0 + 100.0 / -price


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def normalized_name(name: str, overrides: dict[str, str]) -> str:
    return overrides.get(str(name), str(name)).strip().casefold()


def point_in_time_ratings(games: pd.DataFrame, cutoff: pd.Timestamp) -> dict:
    """EWMA ratings using only game rows dated strictly before cutoff."""
    hist = games[games["_date"] < cutoff].copy()
    if hist.empty:
        return {}

    one = hist[["game_date", "team1", "t1_oe", "t1_de", "t1_tempo"]].rename(
        columns={"team1": "team", "t1_oe": "oe", "t1_de": "de", "t1_tempo": "tempo"})
    two = hist[["game_date", "team2", "t2_oe", "t2_de", "t2_tempo"]].rename(
        columns={"team2": "team", "t2_oe": "oe", "t2_de": "de", "t2_tempo": "tempo"})
    long = pd.concat([one, two], ignore_index=True).dropna(subset=["team", "oe", "de", "tempo"])
    if long.empty:
        return {}
    age = (cutoff - pd.to_datetime(long["game_date"])).dt.total_seconds() / 86400.0
    long["weight"] = np.exp(-math.log(2.0) * age.clip(lower=0) / HALF_LIFE_DAYS)

    result = {}
    for team, group in long.groupby("team"):
        w = group["weight"].to_numpy(float)
        result[str(team)] = {
            "oe": float(np.average(group["oe"].astype(float), weights=w)),
            "de": float(np.average(group["de"].astype(float), weights=w)),
            "tempo": float(np.average(group["tempo"].astype(float), weights=w)),
        }
    return result


def projected_home_margin(ratings: dict, away: str, home: str) -> float | None:
    if away not in ratings or home not in ratings or len(ratings) < 2:
        return None
    avg_oe = float(np.mean([v["oe"] for v in ratings.values()]))
    avg_tempo = float(np.mean([v["tempo"] for v in ratings.values()]))
    if avg_oe <= 0 or avg_tempo <= 0:
        return None
    a, h = ratings[away], ratings[home]
    tempo = a["tempo"] * h["tempo"] / avg_tempo
    hca = 3.2
    away_pts = (a["oe"] * h["de"] / avg_oe) * tempo / 100.0 - hca / 2.0
    home_pts = (h["oe"] * a["de"] / avg_oe) * tempo / 100.0 + hca / 2.0
    return home_pts - away_pts


def load_inputs(db_path: Path):
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        odds = pd.read_sql_query(
            "SELECT * FROM odds_snapshots WHERE market IN ('h2h','spreads')", conn)
        games = pd.read_sql_query(
            """SELECT game_date, team1, team2, t1_oe, t1_de, t1_tempo,
                      t2_oe, t2_de, t2_tempo, actual_margin
               FROM games_backtest_d1
               WHERE game_date IS NOT NULL AND actual_margin IS NOT NULL""", conn)
        overrides = dict(conn.execute(
            "SELECT odds_name, torvik_name FROM team_overrides").fetchall())
    return odds, games, overrides


def prepare_games(games: pd.DataFrame, overrides: dict) -> pd.DataFrame:
    g = games.copy()
    g["_date"] = pd.to_datetime(g["game_date"], errors="coerce", utc=True).dt.tz_localize(None)
    g = g.dropna(subset=["_date", "actual_margin", "team1", "team2"])
    g["_date"] = g["_date"].dt.normalize()
    g["_t1"] = g["team1"].map(lambda x: normalized_name(x, overrides))
    g["_t2"] = g["team2"].map(lambda x: normalized_name(x, overrides))
    return g


def find_result(games: pd.DataFrame, away: str, home: str, tip: pd.Timestamp,
                overrides: dict):
    """Return actual home margin, requiring a unique matchup within +/- 1 date."""
    day = tip.tz_convert(None).normalize()
    a, h = normalized_name(away, overrides), normalized_name(home, overrides)
    pair = games[
        (((games["_t1"] == a) & (games["_t2"] == h))
         | ((games["_t1"] == h) & (games["_t2"] == a)))
        & ((games["_date"] - day).abs() <= pd.Timedelta(days=1))
    ]
    if len(pair) != 1:
        return None
    row = pair.iloc[0]
    margin = float(row["actual_margin"])
    if row["_t1"] == h:
        return margin, row["game_date"]
    return -margin, row["game_date"]


def team_price(group: pd.DataFrame, team: str, overrides: dict):
    names = group["outcome_name"].map(lambda x: normalized_name(x, overrides))
    rows = group[names == team]
    if rows.empty or pd.isna(rows.iloc[0]["price"]):
        return None
    return float(rows.iloc[0]["price"])


def latest_snapshot(group: pd.DataFrame) -> pd.DataFrame:
    latest_time = group["captured_dt"].max()
    return group[group["captured_dt"] == latest_time]


def build_dataset(odds, games, overrides, sigma, close_spread_max):
    odds = odds.copy()
    odds["captured_dt"] = pd.to_datetime(odds["captured_at"], utc=True, errors="coerce")
    odds["tip_dt"] = pd.to_datetime(odds["commence_time"], utc=True, errors="coerce")
    odds = odds.dropna(subset=["captured_dt", "tip_dt"])
    # Never use a quote captured at or after scheduled tip.
    odds = odds[odds["captured_dt"] < odds["tip_dt"]]
    games = prepare_games(games, overrides)
    records = []

    for (event_id, book), book_rows in odds.groupby(["event_id", "bookmaker"]):
        h2h_all = book_rows[book_rows["market"] == "h2h"]
        spread_all = book_rows[book_rows["market"] == "spreads"]
        if h2h_all.empty or spread_all.empty:
            continue
        h2h = latest_snapshot(h2h_all)
        spread = latest_snapshot(spread_all)
        first = h2h.iloc[0]
        away, home = first["away_team"], first["home_team"]
        tip = first["tip_dt"]
        result = find_result(games, away, home, tip, overrides)
        if result is None:
            continue
        actual_home_margin, result_date = result

        away_key = normalized_name(away, overrides)
        home_key = normalized_name(home, overrides)
        away_price = team_price(h2h, away_key, overrides)
        home_price = team_price(h2h, home_key, overrides)
        if away_price is None or home_price is None:
            continue
        p_a, p_h = american_prob(away_price), american_prob(home_price)
        if not np.isfinite(p_a + p_h) or p_a + p_h <= 0:
            continue
        market_home = p_h / (p_a + p_h)

        home_spread = spread[
            spread["outcome_name"].map(lambda x: normalized_name(x, overrides)) == home_key
        ]
        if home_spread.empty or pd.isna(home_spread.iloc[0]["point"]):
            continue
        market_home_spread = float(home_spread.iloc[0]["point"])
        if abs(market_home_spread) > close_spread_max:
            continue

        ratings = point_in_time_ratings(games, tip.tz_convert(None).normalize())
        margin = projected_home_margin(ratings, away_key, home_key)
        if margin is None:
            continue
        model_home = min(max(norm_cdf(margin / sigma), 1e-6), 1 - 1e-6)
        actual_home = 1.0 if actual_home_margin > 0 else 0.0
        if actual_home_margin == 0:
            continue

        records.append({
            "event_id": event_id, "commence_time": first["commence_time"],
            "result_game_date": result_date, "away_team": away, "home_team": home,
            "bookmaker": book, "h2h_captured_at": h2h["captured_at"].iloc[0],
            "spread_captured_at": spread["captured_at"].iloc[0],
            "away_price": int(away_price), "home_price": int(home_price),
            "market_home_spread": market_home_spread,
            "model_home_margin": margin, "model_home_prob": model_home,
            "market_home_no_vig_prob": market_home,
            "actual_home_win": actual_home,
            "home_ev_pct": (model_home * decimal_odds(home_price) - 1) * 100,
            "away_ev_pct": ((1 - model_home) * decimal_odds(away_price) - 1) * 100,
            "home_edge_pp": (model_home - market_home) * 100,
            "away_edge_pp": ((1 - model_home) - (1 - market_home)) * 100,
        })
    return pd.DataFrame(records)


def log_loss(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def report(data: pd.DataFrame, min_edge_pp: float, min_ev_pct: float):
    if data.empty:
        print("No matched games. Need pre-tip h2h + spread snapshots and matching completed games.")
        return
    y = data["actual_home_win"].to_numpy(float)
    p_model = data["model_home_prob"].to_numpy(float)
    p_market = data["market_home_no_vig_prob"].to_numpy(float)
    print(f"Matched close-spread book/game observations: {len(data)}")
    print(f"Unique games: {data['event_id'].nunique()}")
    print(f"Model log loss: {log_loss(p_model, y):.5f}")
    print(f"Market no-vig log loss: {log_loss(p_market, y):.5f}")
    print(f"Model Brier: {np.mean((p_model-y)**2):.5f}")
    print(f"Market Brier: {np.mean((p_market-y)**2):.5f}")
    print("\nProbability-edge buckets (best model side; flat 1u stakes):")
    print(f"{'Min |edge|':>12} {'Bets':>7} {'Wins':>7} {'ROI':>9} {'Avg EV':>9}")
    for threshold in [0, 1, 2, 3, 4, 5, 7.5, 10]:
        home_edge = data["home_edge_pp"]
        choose_home = home_edge >= 0
        edge = np.where(choose_home, home_edge, -home_edge)
        price = np.where(choose_home, data["home_price"], data["away_price"])
        prob = np.where(choose_home, p_model, 1 - p_model)
        win = np.where(choose_home, y, 1 - y)
        profit = np.where(win == 1, np.where(price > 0, price / 100, 100 / -price), -1.0)
        mask = edge >= max(threshold, min_edge_pp)
        if not np.any(mask):
            continue
        roi = float(np.mean(profit[mask]) * 100)
        avg_ev = float(np.mean((prob[mask] * np.where(price[mask] > 0,
                       1 + price[mask] / 100, 1 + 100 / -price[mask]) - 1) * 100))
        print(f"{max(threshold,min_edge_pp):11.1f}pp {int(mask.sum()):7d} {int(win[mask].sum()):7d} {roi:8.2f}% {avg_ev:8.2f}%")

    print("\nExpected-ROI filtered strategy:")
    home_ev, away_ev = data["home_ev_pct"], data["away_ev_pct"]
    choose_home = home_ev >= away_ev
    best_ev = np.where(choose_home, home_ev, away_ev)
    best_edge = np.where(choose_home, data["home_edge_pp"], -data["home_edge_pp"])
    price = np.where(choose_home, data["home_price"], data["away_price"])
    win = np.where(choose_home, y, 1 - y)
    profit = np.where(win == 1, np.where(price > 0, price / 100, 100 / -price), -1.0)
    mask = (best_ev >= min_ev_pct) & (best_edge >= min_edge_pp)
    if np.any(mask):
        print(f"Bets: {int(mask.sum())} | wins: {int(win[mask].sum())} | "
              f"ROI: {np.mean(profit[mask])*100:.2f}% | mean model EV: {np.mean(best_ev[mask]):.2f}%")
    else:
        print("No bets passed the configured edge and EV thresholds.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    parser.add_argument("--close-spread-max", type=float, default=DEFAULT_CLOSE_SPREAD_MAX)
    parser.add_argument("--min-edge-pp", type=float, default=DEFAULT_MIN_EDGE_PP)
    parser.add_argument("--min-ev-pct", type=float, default=DEFAULT_MIN_EV_PCT)
    parser.add_argument("--output", type=Path, default=Path("data/moneyline_backtest.csv"))
    args = parser.parse_args()
    if args.sigma <= 0:
        parser.error("--sigma must be positive")

    odds, games, overrides = load_inputs(args.db)
    dataset = build_dataset(odds, games, overrides, args.sigma, args.close_spread_max)
    if not dataset.empty:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_csv(args.output, index=False)
    print(f"Sigma={args.sigma:g}; close spread <= {args.close_spread_max:g}; "
          f"edge threshold={args.min_edge_pp:g}pp; EV threshold={args.min_ev_pct:g}%")
    report(dataset, args.min_edge_pp, args.min_ev_pct)
    if not dataset.empty:
        print(f"\nSaved observation-level results to {args.output}")


if __name__ == "__main__":
    main()
