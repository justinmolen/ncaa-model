"""Generate point-in-time moneyline signals from captured h2h odds.

Run:
    python src/12_moneyline_signals.py

The script reads data/ncaab.db and writes/replaces the moneyline_signals table.
It uses only team-rating rows dated before each game's scheduled tip time.
"""
import argparse
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DB_PATH = Path("data/ncaab.db")
HALF_LIFE_DAYS = 14.0
SPREAD_SIGMA = 11.0
CLOSE_SPREAD_MAX = 6.5


def american_to_implied_prob(price: float) -> float | None:
    if pd.isna(price) or float(price) == 0:
        return None
    price = float(price)
    return 100.0 / (price + 100.0) if price > 0 else -price / (-price + 100.0)


def american_to_decimal_odds(price: float) -> float | None:
    if pd.isna(price) or float(price) == 0:
        return None
    price = float(price)
    return 1.0 + price / 100.0 if price > 0 else 1.0 + 100.0 / -price


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def point_in_time_ratings(games: pd.DataFrame, tip_time: pd.Timestamp) -> dict:
    """EWMA team ratings using records strictly earlier than tip_time."""
    required = {"game_date", "team1", "team2", "t1_oe", "t1_de", "t1_tempo",
                "t2_oe", "t2_de", "t2_tempo"}
    missing = required - set(games.columns)
    if missing:
        raise ValueError(f"games_backtest_d1 is missing columns: {sorted(missing)}")

    t1 = games[["game_date", "team1", "t1_oe", "t1_de", "t1_tempo"]].rename(
        columns={"team1": "team", "t1_oe": "oe", "t1_de": "de", "t1_tempo": "tempo"}
    )
    t2 = games[["game_date", "team2", "t2_oe", "t2_de", "t2_tempo"]].rename(
        columns={"team2": "team", "t2_oe": "oe", "t2_de": "de", "t2_tempo": "tempo"}
    )
    long = pd.concat([t1, t2], ignore_index=True)
    long["dt"] = pd.to_datetime(long["game_date"], errors="coerce", utc=True)
    long = long.dropna(subset=["dt", "team", "oe", "de", "tempo"])
    long = long[long["dt"] < tip_time]
    if long.empty:
        return {}

    age_days = (tip_time - long["dt"]).dt.total_seconds() / 86400.0
    decay = math.log(2.0) / HALF_LIFE_DAYS
    long["weight"] = np.exp(-decay * age_days.clip(lower=0))

    ratings = {}
    for team, group in long.groupby("team"):
        weights = group["weight"].to_numpy(dtype=float)
        if weights.sum() == 0:
            continue
        ratings[team] = {
            "oe": float(np.average(group["oe"].astype(float), weights=weights)),
            "de": float(np.average(group["de"].astype(float), weights=weights)),
            "tempo": float(np.average(group["tempo"].astype(float), weights=weights)),
            "last_date": group["dt"].max().date().isoformat(),
        }
    return ratings


def projected_home_margin(ratings: dict, away_team: str, home_team: str) -> float | None:
    if away_team not in ratings or home_team not in ratings or not ratings:
        return None
    avg_oe = float(np.mean([r["oe"] for r in ratings.values()]))
    avg_tempo = float(np.mean([r["tempo"] for r in ratings.values()]))
    if avg_oe <= 0 or avg_tempo <= 0:
        return None

    away, home = ratings[away_team], ratings[home_team]
    expected_tempo = away["tempo"] * home["tempo"] / avg_tempo
    hca_home = 3.2
    points_away = (away["oe"] * home["de"] / avg_oe) * expected_tempo / 100.0 - hca_home / 2.0
    points_home = (home["oe"] * away["de"] / avg_oe) * expected_tempo / 100.0 + hca_home / 2.0
    return points_home - points_away


def find_team_price(group: pd.DataFrame, team: str, overrides: dict):
    names = group["outcome_name"].map(lambda name: overrides.get(name, name))
    rows = group[names == team]
    if rows.empty:
        return None
    price = rows.iloc[0]["price"]
    return None if pd.isna(price) else float(price)


def find_home_spread(group: pd.DataFrame, home_team: str, overrides: dict):
    spread_rows = group[group["market"] == "spreads"]
    if spread_rows.empty:
        return None
    names = spread_rows["outcome_name"].map(lambda name: overrides.get(name, name))
    home_rows = spread_rows[names == home_team]
    if home_rows.empty or pd.isna(home_rows.iloc[0]["point"]):
        return None
    return float(home_rows.iloc[0]["point"])


def build_signals(odds: pd.DataFrame, games: pd.DataFrame, overrides: dict,
                  sigma: float, close_spread_max: float) -> pd.DataFrame:
    if odds.empty:
        return pd.DataFrame()

    odds = odds.copy()
    odds["captured_dt"] = pd.to_datetime(odds["captured_at"], utc=True, errors="coerce")
    odds["tip_dt"] = pd.to_datetime(odds["commence_time"], utc=True, errors="coerce")
    odds = odds.dropna(subset=["captured_dt", "tip_dt"])
    odds = odds[odds["market"].isin(["h2h", "spreads"])]
    if odds.empty:
        return pd.DataFrame()

    # Latest h2h snapshot per event/book. Pair it with the latest spread snapshot
    # from that same book to identify close-spread games.
    h2h = odds[odds["market"] == "h2h"]
    latest_h2h_times = h2h.groupby(["event_id", "bookmaker"])["captured_dt"].max()
    latest_h2h = h2h.merge(
        latest_h2h_times.rename("latest_capture"),
        left_on=["event_id", "bookmaker", "captured_dt"],
        right_on=["event_id", "bookmaker", "latest_capture"],
        how="inner",
    )

    rows = []
    for (event_id, bookmaker), ml_group in latest_h2h.groupby(["event_id", "bookmaker"]):
        first = ml_group.iloc[0]
        away_raw, home_raw = first["away_team"], first["home_team"]
        away = overrides.get(away_raw, away_raw)
        home = overrides.get(home_raw, home_raw)
        tip = first["tip_dt"]

        away_price = find_team_price(ml_group, away, overrides)
        home_price = find_team_price(ml_group, home, overrides)
        if away_price is None or home_price is None:
            continue
        away_imp = american_to_implied_prob(away_price)
        home_imp = american_to_implied_prob(home_price)
        if away_imp is None or home_imp is None or away_imp + home_imp <= 0:
            continue

        ratings = point_in_time_ratings(games, tip)
        margin = projected_home_margin(ratings, away, home)
        if margin is None:
            continue

        model_home_prob = norm_cdf(margin / sigma)
        model_away_prob = 1.0 - model_home_prob
        total_implied = away_imp + home_imp
        market_away_prob = away_imp / total_implied
        market_home_prob = home_imp / total_implied

        spread_group = odds[
            (odds["event_id"] == event_id)
            & (odds["bookmaker"] == bookmaker)
            & (odds["market"] == "spreads")
        ].sort_values("captured_dt")
        market_home_spread = None
        if not spread_group.empty:
            latest_spread_capture = spread_group["captured_dt"].max()
            spread_group = spread_group[spread_group["captured_dt"] == latest_spread_capture]
            market_home_spread = find_home_spread(spread_group, home, overrides)

        close_spread = (
            market_home_spread is not None
            and abs(market_home_spread) <= close_spread_max
        )
        for side, price, model_prob, market_prob in [
            (away, away_price, model_away_prob, market_away_prob),
            (home, home_price, model_home_prob, market_home_prob),
        ]:
            decimal_odds = american_to_decimal_odds(price)
            edge_pp = (model_prob - market_prob) * 100.0
            ev_pct = (model_prob * decimal_odds - 1.0) * 100.0
            rows.append({
                "captured_at": first["captured_at"],
                "event_id": event_id,
                "commence_time": first["commence_time"],
                "away_team": away,
                "home_team": home,
                "bookmaker": bookmaker,
                "side": side,
                "price": int(price),
                "model_home_margin": round(margin, 3),
                "model_win_prob": round(model_prob, 6),
                "market_no_vig_prob": round(market_prob, 6),
                "edge_pp": round(edge_pp, 3),
                "expected_roi_pct": round(ev_pct, 3),
                "market_home_spread": market_home_spread,
                "is_close_spread": int(close_spread),
                "sigma": sigma,
                "rating_cutoff": tip.isoformat(),
            })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--sigma", type=float, default=SPREAD_SIGMA)
    parser.add_argument("--close-spread-max", type=float, default=CLOSE_SPREAD_MAX)
    args = parser.parse_args()
    if args.sigma <= 0:
        parser.error("--sigma must be positive")

    with sqlite3.connect(args.db) as conn:
        odds = pd.read_sql_query("SELECT * FROM odds_snapshots", conn)
        games = pd.read_sql_query("SELECT * FROM games_backtest_d1", conn)
        overrides = dict(conn.execute(
            "SELECT odds_name, torvik_name FROM team_overrides"
        ).fetchall())

    signals = build_signals(odds, games, overrides, args.sigma, args.close_spread_max)
    columns = [
        "captured_at", "event_id", "commence_time", "away_team", "home_team",
        "bookmaker", "side", "price", "model_home_margin", "model_win_prob",
        "market_no_vig_prob", "edge_pp", "expected_roi_pct", "market_home_spread",
        "is_close_spread", "sigma", "rating_cutoff",
    ]
    with sqlite3.connect(args.db) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS moneyline_signals (
                captured_at TEXT, event_id TEXT, commence_time TEXT,
                away_team TEXT, home_team TEXT, bookmaker TEXT, side TEXT,
                price INTEGER, model_home_margin REAL, model_win_prob REAL,
                market_no_vig_prob REAL, edge_pp REAL, expected_roi_pct REAL,
                market_home_spread REAL, is_close_spread INTEGER, sigma REAL,
                rating_cutoff TEXT
            )
        """)
        conn.execute("DELETE FROM moneyline_signals")
        if not signals.empty:
            signals[columns].to_sql("moneyline_signals", conn, if_exists="append", index=False)

    if signals.empty:
        print("No moneyline signals generated. Confirm h2h snapshots exist and both teams have prior rating data.")
        return
    close = signals[signals["is_close_spread"] == 1]
    print(f"Wrote {len(signals)} moneyline sides across {signals['event_id'].nunique()} games.")
    print(f"Close-spread subset (|home spread| <= {args.close_spread_max:g}): {len(close)} sides.")
    display = ["event_id", "away_team", "home_team", "bookmaker", "side",
               "price", "model_win_prob", "market_no_vig_prob", "edge_pp",
               "expected_roi_pct", "is_close_spread"]
    print(signals.sort_values("edge_pp", ascending=False)[display].to_string(index=False))


if __name__ == "__main__":
    main()
