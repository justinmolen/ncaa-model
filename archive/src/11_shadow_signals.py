import math
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

DB_PATH = Path("data/ncaab.db")
HALF_LIFE_DAYS = 14.0
SPREAD_SIGMA = 11.0
TOTAL_SIGMA = 13.5


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def american_to_implied_prob(odds: float) -> float | None:
    if odds is None or pd.isna(odds) or odds == 0:
        return None
    odds = float(odds)
    if odds > 0:
        return 100.0 / (odds + 100.0)
    return (-odds) / (-odds + 100.0)


def american_to_decimal_odds(odds: float) -> float | None:
    if odds is None or pd.isna(odds) or odds == 0:
        return None
    odds = float(odds)
    if odds > 0:
        return 1.0 + odds / 100.0
    return 1.0 + 100.0 / (-odds)


def compute_ewma_ratings(games: pd.DataFrame) -> dict[str, dict]:
    t1 = games[["game_date", "team1", "t1_oe", "t1_de", "t1_tempo"]].rename(
        columns={"team1": "team", "t1_oe": "oe", "t1_de": "de", "t1_tempo": "tempo"}
    )
    t2 = games[["game_date", "team2", "t2_oe", "t2_de", "t2_tempo"]].rename(
        columns={"team2": "team", "t2_oe": "oe", "t2_de": "de", "t2_tempo": "tempo"}
    )
    long = pd.concat([t1, t2], ignore_index=True).dropna(subset=["game_date", "oe", "de", "tempo"])
    long["dt"] = pd.to_datetime(long["game_date"], errors="coerce")
    long = long.dropna(subset=["dt"]).sort_values("dt")

    ref_date = long["dt"].max()
    decay_lambda = math.log(2.0) / HALF_LIFE_DAYS
    long["weight"] = np.exp(-decay_lambda * (ref_date - long["dt"]).dt.days.clip(lower=0))

    out = {}
    for team, grp in long.groupby("team"):
        w = grp["weight"].to_numpy(dtype=float)
        if w.sum() <= 0:
            continue
        out[team] = {
            "last_date": grp["dt"].max().strftime("%Y-%m-%d"),
            "ewma_oe": float(np.average(grp["oe"], weights=w)),
            "ewma_de": float(np.average(grp["de"], weights=w)),
            "ewma_tempo": float(np.average(grp["tempo"], weights=w)),
        }
    return out


def extract_market_line(
    grp: pd.DataFrame, market: str, home_team: str, overrides: dict
) -> float | None:
    if market == "spreads":
        row = grp[grp["outcome_name"].map(lambda x: overrides.get(x, x)) == home_team]
        return float(row["point"].iloc[0]) if not row.empty and pd.notna(row["point"].iloc[0]) else None
    if market == "totals":
        row = grp[grp["outcome_name"].str.lower() == "over"]
        return float(row["point"].iloc[0]) if not row.empty and pd.notna(row["point"].iloc[0]) else None
    return None


def extract_two_sided_novig(
    grp: pd.DataFrame,
    market: str,
    away_team: str,
    home_team: str,
    side: str,
    overrides: dict,
) -> tuple[float, float | None]:
    """Return (no_vig_prob_for_side, side_price_from_snapshot)."""
    if grp.empty or "price" not in grp.columns:
        return np.nan, None

    if market == "spreads":
        norm_names = grp["outcome_name"].map(lambda x: overrides.get(x, x))
        away_rows = grp[norm_names == away_team]
        home_rows = grp[norm_names == home_team]
        if away_rows.empty or home_rows.empty:
            return np.nan, None
        price_a = away_rows["price"].iloc[0]
        price_h = home_rows["price"].iloc[0]
        p_a = american_to_implied_prob(price_a)
        p_h = american_to_implied_prob(price_h)
        if p_a is None or p_h is None or (p_a + p_h) <= 0:
            return np.nan, None
        total_p = p_a + p_h
        if side == away_team:
            return round(p_a / total_p, 4), float(price_a)
        if side == home_team:
            return round(p_h / total_p, 4), float(price_h)
        return np.nan, None

    if market == "totals":
        lower_names = grp["outcome_name"].str.lower()
        over_rows = grp[lower_names == "over"]
        under_rows = grp[lower_names == "under"]
        if over_rows.empty or under_rows.empty:
            return np.nan, None
        price_o = over_rows["price"].iloc[0]
        price_u = under_rows["price"].iloc[0]
        p_o = american_to_implied_prob(price_o)
        p_u = american_to_implied_prob(price_u)
        if p_o is None or p_u is None or (p_o + p_u) <= 0:
            return np.nan, None
        total_p = p_o + p_u
        side_l = str(side).lower()
        if side_l == "over":
            return round(p_o / total_p, 4), float(price_o)
        if side_l == "under":
            return round(p_u / total_p, 4), float(price_u)
        return np.nan, None

    return np.nan, None


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        trades = pd.read_sql("SELECT * FROM paper_trades", conn)
        games = pd.read_sql("SELECT * FROM games_backtest_d1", conn)
        odds = pd.read_sql("SELECT * FROM odds_snapshots", conn)
        overrides = dict(conn.execute("SELECT odds_name, torvik_name FROM team_overrides").fetchall())
        existing_cols = [r[1] for r in conn.execute("PRAGMA table_info(edge_signals)")]

    if trades.empty:
        print("No rows in paper_trades; nothing to score.")
        return

    ewma = compute_ewma_ratings(games)
    avg_oe = float(np.mean([v["ewma_oe"] for v in ewma.values()]))
    avg_tempo = float(np.mean([v["ewma_tempo"] for v in ewma.values()]))

    odds = odds.copy()
    odds["captured_dt"] = pd.to_datetime(odds["captured_at"], utc=True, errors="coerce")

    latest_caps = (
        odds.groupby(["event_id", "bookmaker", "market"], as_index=False)["captured_at"]
        .max()
    )
    latest_odds = odds.merge(
        latest_caps,
        on=["event_id", "bookmaker", "market", "captured_at"],
        how="inner",
    )

    rows_out = []
    for r in trades.itertuples(index=False):
        ra = ewma.get(r.away_team)
        rh = ewma.get(r.home_team)

        ewma_line = np.nan
        ewma_edge = np.nan
        tempo_diff = np.nan
        model_win_prob = np.nan
        if ra and rh:
            exp_tempo = (ra["ewma_tempo"] * rh["ewma_tempo"]) / avg_tempo
            hca_home = 3.2
            pts_away = (ra["ewma_oe"] * rh["ewma_de"] / avg_oe) * exp_tempo / 100.0 - hca_home / 2.0
            pts_home = (rh["ewma_oe"] * ra["ewma_de"] / avg_oe) * exp_tempo / 100.0 + hca_home / 2.0
            tempo_diff = round(abs(ra["ewma_tempo"] - rh["ewma_tempo"]), 2)

            if r.market == "spreads":
                ewma_line = round(-(pts_home - pts_away), 2)
                edge_home = r.market_line - ewma_line
                ewma_side = r.home_team if edge_home > 0 else r.away_team
                signed_edge = abs(edge_home) if ewma_side == r.side else -abs(edge_home)
                ewma_edge = round(signed_edge, 2)
                model_win_prob = round(norm_cdf(signed_edge / SPREAD_SIGMA), 4)
            elif r.market == "totals":
                ewma_line = round(pts_home + pts_away, 2)
                diff = ewma_line - r.market_line
                ewma_side = "Over" if diff > 0 else "Under"
                signed_edge = abs(diff) if ewma_side == r.side else -abs(diff)
                ewma_edge = round(signed_edge, 2)
                model_win_prob = round(norm_cdf(signed_edge / TOTAL_SIGMA), 4)

        tip_dt = pd.to_datetime(r.commence_time, utc=True, errors="coerce")
        rest_away = rest_home = np.nan
        if pd.notna(tip_dt):
            if ra:
                rest_away = float((tip_dt.tz_localize(None) - pd.to_datetime(ra["last_date"])).days)
            if rh:
                rest_home = float((tip_dt.tz_localize(None) - pd.to_datetime(rh["last_date"])).days)
        rest_diff = (rest_home - rest_away) if (pd.notna(rest_home) and pd.notna(rest_away)) else np.nan

        sub = latest_odds[(latest_odds["event_id"] == r.event_id) & (latest_odds["market"] == r.market)]
        book_lines = []
        no_vig_prob = np.nan
        snap_side_price = None

        for book_name, grp in sub.groupby("bookmaker"):
            val = extract_market_line(grp, r.market, r.home_team, overrides)
            if val is not None:
                book_lines.append(val)
            if str(book_name).lower() == str(r.bookmaker).lower():
                no_vig_prob, snap_side_price = extract_two_sided_novig(
                    grp, r.market, r.away_team, r.home_team, r.side, overrides
                )

        # Fallback if the exact bookmaker wasn't matched in latest_odds
        if pd.isna(no_vig_prob) and not sub.empty:
            fallback_grp = sub[sub["bookmaker"].str.lower() == str(r.bookmaker).lower()]
            if not fallback_grp.empty:
                no_vig_prob, snap_side_price = extract_two_sided_novig(
                    fallback_grp, r.market, r.away_team, r.home_team, r.side, overrides
                )

        effective_price = snap_side_price if snap_side_price is not None else getattr(r, "price", None)
        dec_odds = american_to_decimal_odds(effective_price)
        edge_ev_pct = (
            round((float(model_win_prob) * dec_odds - 1.0) * 100.0, 2)
            if (pd.notna(model_win_prob) and dec_odds is not None)
            else np.nan
        )

        consensus_line = round(float(np.mean(book_lines)), 2) if book_lines else np.nan
        book_vs_consensus = round(r.market_line - consensus_line, 2) if pd.notna(consensus_line) else np.nan
        high_mismatch = int(pd.notna(tempo_diff) and tempo_diff >= 6.0)

        hist = odds[
            (odds["event_id"] == r.event_id)
            & (odds["bookmaker"] == r.bookmaker)
            & (odds["market"] == r.market)
        ].sort_values("captured_dt")
        series = []
        for _, grp in hist.groupby("captured_at", sort=True):
            val = extract_market_line(grp, r.market, r.home_team, overrides)
            if val is not None:
                series.append(val)

        open_line = series[0] if series else np.nan
        prev_line = series[-2] if len(series) >= 2 else np.nan
        line_move_since_open = round(r.market_line - open_line, 2) if pd.notna(open_line) else np.nan
        line_move_prev_poll = round(r.market_line - prev_line, 2) if pd.notna(prev_line) else np.nan

        rows_out.append({
            "captured_at": r.captured_at,
            "event_id": r.event_id,
            "bookmaker": r.bookmaker,
            "market": r.market,
            "side": r.side,
            "market_line": r.market_line,
            "ewma_line": ewma_line,
            "ewma_edge": ewma_edge,
            "tempo_diff": tempo_diff,
            "high_mismatch": high_mismatch,
            "rest_away": rest_away,
            "rest_home": rest_home,
            "rest_diff": rest_diff,
            "consensus_line": consensus_line,
            "book_vs_consensus": book_vs_consensus,
            "line_move_since_open": line_move_since_open,
            "line_move_prev_poll": line_move_prev_poll,
            "no_vig_prob": no_vig_prob,
            "model_win_prob": model_win_prob,
            "edge_ev_pct": edge_ev_pct,
            "ticket_pct": np.nan,
            "money_pct": np.nan,
            "handle_gap": np.nan,
            "rlm_flag": np.nan,
            "clv_pts": np.nan,
        })

    out_df = pd.DataFrame(rows_out)
    insert_cols = [c for c in existing_cols if c in out_df.columns]
    placeholders = ",".join(["?"] * len(insert_cols))
    col_sql = ",".join(insert_cols)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM edge_signals")
        for tup in out_df[insert_cols].itertuples(index=False):
            conn.execute(f"INSERT INTO edge_signals ({col_sql}) VALUES ({placeholders})", tuple(tup))
        conn.commit()

    display_cols = [
        c for c in [
            "event_id", "market", "side", "ewma_edge",
            "no_vig_prob", "model_win_prob", "edge_ev_pct"
        ] if c in out_df.columns
    ]
    print(out_df[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()
