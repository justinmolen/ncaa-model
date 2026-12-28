# --- PRESERVED_CLOSES_GUARD ---

PRESERVED_COLS = (
    "closing_line",
    "closing_price",
    "closing_home_price",
    "closing_away_price",
    "closing_no_vig_prob",
    "vig_free_clv",
    "clv_pts",
    "actual_result",
    "grade",
    "realized_pnl",
)


def snapshot_eval_closes(conn, as_of_dates=None):
    existing_cols = {
        r[1] for r in conn.execute("PRAGMA table_info(paper_trades_ewma_eval)").fetchall()
    }
    cols = [c for c in PRESERVED_COLS if c in existing_cols]
    if not cols:
        return cols, {}

    select_sql = f"SELECT as_of_date, event_id, side, {', '.join(cols)} FROM paper_trades_ewma_eval"
    params = ()
    if as_of_dates:
        placeholders = ",".join("?" for _ in as_of_dates)
        select_sql += f" WHERE as_of_date IN ({placeholders})"
        params = tuple(as_of_dates)

    saved = {}
    for row in conn.execute(select_sql, params).fetchall():
        key = (str(row[0]), str(row[1]), str(row[2]))
        saved[key] = dict(zip(cols, row[3:]))
    return cols, saved


def restore_eval_closes(conn, cols, saved):
    if not cols or not saved:
        return 0
    set_clause = ", ".join(f"{c} = COALESCE(?, {c})" for c in cols)
    sql = f"""
        UPDATE paper_trades_ewma_eval
        SET {set_clause}
        WHERE as_of_date = ? AND event_id = ? AND side = ?
    """
    restored = 0
    for (as_of_date, event_id, side), vals in saved.items():
        params = [vals.get(c) for c in cols] + [as_of_date, event_id, side]
        cur = conn.execute(sql, params)
        restored += cur.rowcount
    return restored


import math
import sqlite3
import numpy as np
import pandas as pd

DB_PATH = "data/ncaab.db"
AS_OF_DATE = "2026-12-25"

# Calibrated from games_backtest_d1 (2,221 games) + sos_board_rankings
HCA_POINTS = 3.2
SOS_WEIGHT = 0.05
RATING_TO_PTS = 0.40
EWMA_ALPHA = 0.35

SPREAD_SIGMA = 11.2
TOTAL_SIGMA = 19.9
MARGIN_BIAS = 1.48
TOTAL_BIAS = -0.55

# Market-proximity controls:
# MARKET_ANCHOR_WEIGHT = weight placed on market_line when building fair_line for EV/sizing.
# Set to 0.0 to inspect pure unshrunk model EV; 0.70-0.85 keeps fair_line close to consensus.
MARKET_ANCHOR_WEIGHT = 0.80
OUTLIER_SPREAD_GAP = 5.0
OUTLIER_TOTAL_GAP = 7.0


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def american_to_decimal(odds: float) -> float:
    if odds >= 0:
        return 1.0 + (odds / 100.0)
    return 1.0 + (100.0 / abs(odds))


def compute_edge_ev_pct(cover_prob: float, american_odds: float) -> float:
    dec = american_to_decimal(american_odds)
    return (cover_prob * dec - 1.0) * 100.0


def detect_market_sign_convention(df: pd.DataFrame) -> str:
    """
    Checks whether spread market_line in paper_trades is stored on the picked side's
    convention (e.g., San Diego St. -9.5, Clemson +10.5) or home-relative.
    Returns 'picked_side' or 'home_relative'.
    """
    spreads = df[~df["side"].str.lower().isin(("over", "under"))]
    if spreads.empty:
        return "picked_side"

    agreements = 0
    total = 0
    for _, row in spreads.iterrows():
        side_low = str(row["side"]).strip().lower()
        is_home = side_low in ("home", str(row["home_canon"]).lower(), str(row["home_team"]).lower())
        if is_home:
            continue
        total += 1
        # Away pick: if both model_line and market_line share sign with each other,
        # they are likely already stored on the picked-side convention.
        if np.sign(float(row["model_line"])) == np.sign(float(row["market_line"])):
            agreements += 1

    if total == 0:
        return "picked_side"
    return "picked_side" if agreements >= total / 2.0 else "home_relative"


def ensure_eval_columns(conn: sqlite3.Connection) -> None:
    existing = {
        r[1] for r in conn.execute("PRAGMA table_info(paper_trades_ewma_eval)").fetchall()
    }
    wanted = {
        "market_gap_abs": "REAL",
        "shrunk_line": "REAL",
        "shrunk_cover_prob_pct": "REAL",
        "shrunk_edge_ev_pct": "REAL",
        "outlier_flag": "TEXT",
    }
    for col, col_type in wanted.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE paper_trades_ewma_eval ADD COLUMN {col} {col_type}")


with sqlite3.connect(DB_PATH) as conn:
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_sos_board_date_canon
        ON sos_board_rankings (as_of_date, team_canon)
    """)

    query = """
    WITH pt_norm AS (
        SELECT
            p.rowid AS pt_rowid,
            p.captured_at,
            p.event_id,
            p.commence_time,
            p.away_team,
            p.home_team,
            COALESCE(a.canon_name, p.away_team) AS away_canon,
            COALESCE(h.canon_name, p.home_team) AS home_canon,
            p.bookmaker,
            p.market,
            p.side,
            p.model_line,
            p.market_line,
            p.price,
            p.abs_edge
        FROM paper_trades p
        LEFT JOIN team_aliases a ON a.raw_name = p.away_team
        LEFT JOIN team_aliases h ON h.raw_name = p.home_team
    )
    SELECT
        pt.*,
        sa.net_rating AS away_net,
        sa.sos_net    AS away_sos_net,
        sh.net_rating AS home_net,
        sh.sos_net    AS home_sos_net
    FROM pt_norm pt
    LEFT JOIN sos_board_rankings sa
        ON sa.team_canon = pt.away_canon AND sa.as_of_date = ?
    LEFT JOIN sos_board_rankings sh
        ON sh.team_canon = pt.home_canon AND sh.as_of_date = ?
    ORDER BY pt.commence_time, pt.event_id
    """
    df = pd.read_sql_query(query, conn, params=(AS_OF_DATE, AS_OF_DATE))

market_conv = detect_market_sign_convention(df)
if market_conv == "home_relative":
    _side_low = df["side"].astype(str).str.strip().str.lower()
    _home_names = set(
        df["home_canon"].astype(str).str.strip().str.lower().tolist()
        + df["home_team"].astype(str).str.strip().str.lower().tolist()
        + ["home"]
    )
    _away_spreads = df[~_side_low.isin(("over", "under")) & ~_side_low.isin(_home_names)]
    if not _away_spreads.empty and (_away_spreads["market_line"] > 0).any():
        print("WARNING: market_conv='home_relative' despite positive away market_line values; verify convention.")


def evaluate_row(row):
    side_raw = str(row["side"]).strip()
    side_low = side_raw.lower()
    price = float(row["price"])
    model_line = float(row["model_line"])
    mkt_raw = float(row["market_line"])

    away_net = 0.0 if pd.isna(row["away_net"]) else float(row["away_net"])
    home_net = 0.0 if pd.isna(row["home_net"]) else float(row["home_net"])
    away_sos = 0.0 if pd.isna(row["away_sos_net"]) else float(row["away_sos_net"])
    home_sos = 0.0 if pd.isna(row["home_sos_net"]) else float(row["home_sos_net"])

    # Totals branch
    if side_low in ("over", "under"):
        sos_total_adj = 0.1 * ((home_sos + away_sos) / 2.0)
        sos_adj_line = model_line + sos_total_adj + TOTAL_BIAS
        ewma_line = EWMA_ALPHA * sos_adj_line + (1.0 - EWMA_ALPHA) * model_line

        if side_low == "over":
            z_raw = (ewma_line - mkt_raw) / TOTAL_SIGMA
            gap_abs = abs(ewma_line - mkt_raw)
        else:
            z_raw = (mkt_raw - ewma_line) / TOTAL_SIGMA
            gap_abs = abs(mkt_raw - ewma_line)

        p_raw = norm_cdf(z_raw)
        ev_raw = compute_edge_ev_pct(p_raw, price)

        # Market-anchored shrinkage for realistic consensus proximity
        shrunk_line = MARKET_ANCHOR_WEIGHT * mkt_raw + (1.0 - MARKET_ANCHOR_WEIGHT) * ewma_line
        z_shrunk = (shrunk_line - mkt_raw) / TOTAL_SIGMA if side_low == "over" else (mkt_raw - shrunk_line) / TOTAL_SIGMA
        p_shrunk = norm_cdf(z_shrunk)
        ev_shrunk = compute_edge_ev_pct(p_shrunk, price)

        flags = []
        if gap_abs >= OUTLIER_TOTAL_GAP:
            flags.append("TOTAL_GAP_OUTLIER")
        if abs(model_line - mkt_raw) >= OUTLIER_TOTAL_GAP:
            flags.append("MODEL_DRIFT")

        return pd.Series([
            round(sos_adj_line, 2),
            round(ewma_line, 2),
            round(p_raw * 100.0, 2),
            round(ev_raw, 2),
            round(gap_abs, 2),
            round(shrunk_line, 2),
            round(p_shrunk * 100.0, 2),
            round(ev_shrunk, 2),
            ",".join(flags) if flags else "OK",
        ])

    # Spread branch
    is_home = side_low in ("home", str(row["home_canon"]).lower(), str(row["home_team"]).lower())
    rating_diff_pts = RATING_TO_PTS * (home_net - away_net) + HCA_POINTS
    sos_diff_pts = RATING_TO_PTS * SOS_WEIGHT * (home_sos - away_sos)
    home_spread_sos = -(rating_diff_pts + sos_diff_pts)
    picked_spread_sos = (home_spread_sos if is_home else -home_spread_sos) + (-MARGIN_BIAS if is_home else MARGIN_BIAS)

    # Keep EWMA anchored to model_line (already on picked-side convention)
    ewma_line = EWMA_ALPHA * picked_spread_sos + (1.0 - EWMA_ALPHA) * model_line

    # Normalize market_line to picked-side convention if needed
    picked_mkt = mkt_raw
    if not is_home and market_conv == "home_relative":
        picked_mkt = -mkt_raw

    # Negative spread = favorite, positive = dog.
    # Side covers when actual_margin_for_side > picked_mkt  <=>  (picked_mkt - ewma_line) / sigma
    z_raw = (picked_mkt - ewma_line) / SPREAD_SIGMA
    gap_abs = abs(picked_mkt - ewma_line)
    p_raw = norm_cdf(z_raw)
    ev_raw = compute_edge_ev_pct(p_raw, price)

    shrunk_line = MARKET_ANCHOR_WEIGHT * picked_mkt + (1.0 - MARKET_ANCHOR_WEIGHT) * ewma_line
    z_shrunk = (picked_mkt - shrunk_line) / SPREAD_SIGMA
    p_shrunk = norm_cdf(z_shrunk)
    ev_shrunk = compute_edge_ev_pct(p_shrunk, price)

    flags = []
    if gap_abs >= OUTLIER_SPREAD_GAP:
        flags.append("SPREAD_GAP_OUTLIER")
    has_sign_split = (
        np.sign(picked_spread_sos) != 0
        and np.sign(model_line) != 0
        and np.sign(picked_spread_sos) != np.sign(model_line)
    )
    if has_sign_split:
        flags.append("SOS_MODEL_SIGN_SPLIT")

    out_shrunk_prob = None if has_sign_split else round(p_shrunk * 100.0, 2)
    out_shrunk_ev = None if has_sign_split else round(ev_shrunk, 2)

    return pd.Series([
        round(picked_spread_sos, 2),
        round(ewma_line, 2),
        round(p_raw * 100.0, 2),
        round(ev_raw, 2),
        round(gap_abs, 2),
        round(shrunk_line, 2),
        out_shrunk_prob,
        out_shrunk_ev,
        ",".join(flags) if flags else "OK",
    ])


eval_cols = [
    "sos_adj_line", "ewma_line", "cover_prob_pct", "edge_ev_pct",
    "market_gap_abs", "shrunk_line", "shrunk_cover_prob_pct",
    "shrunk_edge_ev_pct", "outlier_flag",
]
df[eval_cols] = df.apply(evaluate_row, axis=1)
df["ewma_vs_model_delta"] = (df["ewma_line"] - df["model_line"]).round(2)

preview_cols = [
    "away_canon", "home_canon", "side", "price",
    "model_line", "market_line", "ewma_line", "shrunk_line",
    "edge_ev_pct", "shrunk_edge_ev_pct", "outlier_flag",
]
print(f"Detected spread market convention: {market_conv}")
print(df[preview_cols].to_string(index=False))

with sqlite3.connect(DB_PATH) as conn:
    ensure_eval_columns(conn)
    _pres_cols, _saved_closes = snapshot_eval_closes(conn, [AS_OF_DATE])
    conn.execute("DELETE FROM paper_trades_ewma_eval WHERE as_of_date = ?", (AS_OF_DATE,))
    out = df[[
        "event_id", "commence_time", "away_canon", "home_canon",
        "bookmaker", "market", "side", "price", "model_line",
        "market_line", "sos_adj_line", "ewma_line",
        "ewma_vs_model_delta", "cover_prob_pct", "edge_ev_pct",
        "market_gap_abs", "shrunk_line", "shrunk_cover_prob_pct",
        "shrunk_edge_ev_pct", "outlier_flag",
    ]].copy()
    out.insert(0, "as_of_date", AS_OF_DATE)
    out.to_sql("paper_trades_ewma_eval", conn, if_exists="append", index=False)
    _restored = restore_eval_closes(conn, _pres_cols, _saved_closes)
    print(f"Restored closing/grade fields on {_restored} row(s) for {AS_OF_DATE}.")

print(f"\nSaved {len(out)} rows to paper_trades_ewma_eval for {AS_OF_DATE}.")


if __name__ == '__main__':
    # If your main() commits directly, wrap calls with snapshot_eval_closes / restore_eval_closes
    pass
