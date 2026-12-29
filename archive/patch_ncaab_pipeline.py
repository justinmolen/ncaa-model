from __future__ import annotations

import csv
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/ncaab.db")
EXPORT_PATH = Path("exports/edge_signals_enriched.csv")

SPREAD_STD = 11.0
TOTAL_STD = 12.5
DEFAULT_DEC_ODDS = 100.0 / 110.0 + 1.0  # -110 -> 1.90909


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def american_to_implied_prob(odds: float) -> float:
    if odds < 0:
        return (-odds) / (-odds + 100.0)
    return 100.0 / (odds + 100.0)


def two_way_no_vig_prob(side_odds: float, opp_odds: float) -> float:
    p_side = american_to_implied_prob(side_odds)
    p_opp = american_to_implied_prob(opp_odds)
    return p_side / (p_side + p_opp)


def compute_market_probability(market: str, side: str, market_line: float, ewma_line: float) -> tuple[float, float]:
    market_norm = market.strip().lower()
    side_norm = side.strip().lower()

    if market_norm == "spreads":
        directional_edge = ewma_line - market_line if market_line < 0 else market_line - ewma_line
        z = directional_edge / SPREAD_STD
        return round(directional_edge, 2), round(normal_cdf(z), 4)

    if market_norm == "totals":
        raw_diff = ewma_line - market_line
        directional_edge = -raw_diff if side_norm == "under" else raw_diff
        z = directional_edge / TOTAL_STD
        return round(directional_edge, 2), round(normal_cdf(z), 4)

    raise ValueError(f"Unsupported market: {market}")


def ensure_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    for col, col_type in columns.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}")


def migrate_db(conn: sqlite3.Connection) -> None:
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if "edge_signals" in tables:
        ensure_columns(
            conn,
            "edge_signals",
            {
                "captured_to_tip_mins": "REAL",
                "closing_line": "REAL",
                "closing_no_vig_prob": "REAL",
                "line_move_pts": "REAL",
            },
        )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS shadow_signals (
            signal_key TEXT PRIMARY KEY,
            captured_at TEXT NOT NULL,
            tipoff_at_utc TEXT NOT NULL,
            captured_to_tip_mins REAL,
            bookmaker TEXT NOT NULL,
            market TEXT NOT NULL,
            side TEXT NOT NULL,
            away_canon TEXT NOT NULL,
            home_canon TEXT NOT NULL,
            market_line REAL NOT NULL,
            ewma_line REAL NOT NULL,
            ewma_edge REAL NOT NULL,
            no_vig_prob REAL NOT NULL,
            model_win_prob REAL NOT NULL,
            edge_ev_pct REAL NOT NULL,
            line_move_pts REAL,
            closing_line REAL,
            closing_no_vig_prob REAL,
            clv_pts REAL,
            side_flip_flag INTEGER NOT NULL DEFAULT 0,
            actionable_flag TEXT NOT NULL
        )
        """
    )


def seed_new_slate_markets(conn: sqlite3.Connection) -> None:
    captured_at = datetime.now(timezone.utc).isoformat()
    updates = [
        ("uva_clem_tot", "2026-12-29T17:00:00Z", "consensus", "totals", "Under", "Virginia", "Clemson", 145.0, 140.5, 144.29, -113, -107, 0),
        ("syr_fsu_spr", "2026-12-29T23:00:00Z", "consensus", "spreads", "Syracuse", "Syracuse", "Florida St.", None, 1.5, 1.5, -115, -105, 0),
        ("ncst_mia_spr", "2026-12-30T01:00:00Z", "consensus", "spreads", "N.C. State", "N.C. State", "Miami FL", None, 10.5, 10.5, -115, -105, 0),
        ("sdsu_ucla_spr_audit", "2026-12-30T03:00:00Z", "consensus", "spreads", "UCLA", "San Diego St.", "UCLA", -9.5, -9.5, -7.57, -109, -111, 1),
        ("fla_tex_spr", "2026-12-30T23:00:00Z", "consensus", "spreads", "Florida", "Florida", "Texas", None, 2.5, 2.5, -110, -110, 0),
    ]

    cap_dt = datetime.fromisoformat(captured_at)
    for key, tip_utc, book, market, side, away, home, prev_line, mkt_line, ewma_line, side_odds, opp_odds, flip in updates:
        tip_dt = datetime.fromisoformat(tip_utc.replace("Z", "+00:00"))
        mins_to_tip = round((tip_dt - cap_dt).total_seconds() / 60.0, 1)
        line_move = round(mkt_line - prev_line, 2) if prev_line is not None else 0.0
        no_vig = round(two_way_no_vig_prob(side_odds, opp_odds), 4)
        edge, win_prob = compute_market_probability(market, side, mkt_line, ewma_line)
        ev_pct = round((win_prob * DEFAULT_DEC_ODDS - 1.0) * 100.0, 2)
        flag = "BET_SHADOW" if ev_pct >= 2.0 else "PASS"

        conn.execute(
            """
            INSERT INTO shadow_signals (
                signal_key, captured_at, tipoff_at_utc, captured_to_tip_mins,
                bookmaker, market, side, away_canon, home_canon,
                market_line, ewma_line, ewma_edge, no_vig_prob, model_win_prob,
                edge_ev_pct, line_move_pts, closing_line, closing_no_vig_prob,
                clv_pts, side_flip_flag, actionable_flag
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?)
            ON CONFLICT(signal_key) DO UPDATE SET
                captured_at = excluded.captured_at,
                captured_to_tip_mins = excluded.captured_to_tip_mins,
                market_line = excluded.market_line,
                ewma_edge = excluded.ewma_edge,
                no_vig_prob = excluded.no_vig_prob,
                model_win_prob = excluded.model_win_prob,
                edge_ev_pct = excluded.edge_ev_pct,
                line_move_pts = excluded.line_move_pts,
                side_flip_flag = excluded.side_flip_flag,
                actionable_flag = excluded.actionable_flag
            """,
            (
                key, captured_at, tip_utc, mins_to_tip,
                book, market, side, away, home,
                mkt_line, ewma_line, edge, no_vig, win_prob,
                ev_pct, line_move, flip, flag,
            ),
        )


def export_shadow_csv(conn: sqlite3.Connection) -> None:
    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    selected = [
        "signal_key", "captured_at", "tipoff_at_utc", "captured_to_tip_mins",
        "bookmaker", "market", "side", "away_canon", "home_canon",
        "market_line", "ewma_line", "ewma_edge", "line_move_pts",
        "no_vig_prob", "model_win_prob", "edge_ev_pct",
        "closing_line", "closing_no_vig_prob", "clv_pts",
        "side_flip_flag", "actionable_flag",
    ]
    rows = conn.execute(f"SELECT {', '.join(selected)} FROM shadow_signals ORDER BY tipoff_at_utc, market, signal_key").fetchall()
    with EXPORT_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(selected)
        writer.writerows(rows)


def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        migrate_db(conn)
        seed_new_slate_markets(conn)
        export_shadow_csv(conn)
        conn.commit()
    print(f"Patched {DB_PATH} and wrote {EXPORT_PATH}")


if __name__ == "__main__":
    main()
