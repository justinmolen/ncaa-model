import re
import sqlite3
import sys
import pandas as pd

DB_PATH = "data/ncaab.db"
AS_OF_DATE = "2026-12-25"
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/closes_2026-12-25.csv"

NEW_COLUMNS = {
    "closing_price": "REAL",
    "closing_home_price": "REAL",
    "closing_away_price": "REAL",
    "closing_no_vig_prob": "REAL",
    "vig_free_clv": "REAL",
}


def norm_team(name: str | None) -> str:
    if not name:
        return ""
    s = name.strip().lower()
    s = re.sub(r"\bstate\b", "st.", s)
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def resolve_side_price(
    market: str | None,
    side: str | None,
    away_canon: str | None,
    home_canon: str | None,
    hp: float | None,
    ap: float | None,
) -> float | None:
    mkt = (market or "").strip().lower()
    s = (side or "").strip().lower()

    if mkt in ("totals", "total"):
        if s == "over":
            return hp
        if s == "under":
            return ap
        return None

    if s == "home":
        return hp
    if s == "away":
        return ap

    side_n = norm_team(side)
    home_n = norm_team(home_canon)
    away_n = norm_team(away_canon)

    if side_n and home_n and (side_n == home_n or side_n in home_n or home_n in side_n):
        return hp
    if side_n and away_n and (side_n == away_n or side_n in away_n or away_n in side_n):
        return ap
    return None


def implied_prob(american: float) -> float:
    return 100.0 / (american + 100.0) if american >= 0 else abs(american) / (abs(american) + 100.0)


def american_to_decimal(american: float) -> float:
    return 1.0 + american / 100.0 if american >= 0 else 1.0 + 100.0 / abs(american)


def american_profit_per_unit(american: float) -> float:
    return american / 100.0 if american >= 0 else 100.0 / abs(american)


def migrate(conn: sqlite3.Connection) -> None:
    existing = {r[1] for r in conn.execute("PRAGMA table_info(paper_trades_ewma_eval)").fetchall()}
    for col, col_type in NEW_COLUMNS.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE paper_trades_ewma_eval ADD COLUMN {col} {col_type}")


with sqlite3.connect(DB_PATH) as conn:
    migrate(conn)
    closes = pd.read_csv(CSV_PATH)

    imported = 0
    unmapped_prices = 0
    for _, r in closes.iterrows():
        event_id = str(r["event_id"]).strip()
        market = str(r["market"]).strip() if "market" in r and pd.notna(r.get("market")) else None
        side = str(r["side"]).strip()
        away_c = str(r["away_canon"]).strip() if "away_canon" in r and pd.notna(r.get("away_canon")) else None
        home_c = str(r["home_canon"]).strip() if "home_canon" in r and pd.notna(r.get("home_canon")) else None
        close_line = float(r["closing_line"]) if pd.notna(r.get("closing_line")) else None
        hp = float(r["closing_home_price"]) if pd.notna(r.get("closing_home_price")) else None
        ap = float(r["closing_away_price"]) if pd.notna(r.get("closing_away_price")) else None
        actual = float(r["actual_result"]) if pd.notna(r.get("actual_result")) else None

        db_meta = conn.execute(
            """
            SELECT market, away_canon, home_canon
            FROM paper_trades_ewma_eval
            WHERE as_of_date = ? AND event_id = ? AND side = ?
            LIMIT 1
            """,
            (AS_OF_DATE, event_id, side),
        ).fetchone()
        if db_meta:
            market = market or db_meta[0]
            away_c = away_c or db_meta[1]
            home_c = home_c or db_meta[2]

        close_price = resolve_side_price(market, side, away_c, home_c, hp, ap)
        if (hp is not None or ap is not None) and close_price is None:
            unmapped_prices += 1

        cur = conn.execute(
            """
            UPDATE paper_trades_ewma_eval
            SET closing_line = COALESCE(?, closing_line),
                closing_price = COALESCE(?, closing_price),
                closing_home_price = COALESCE(?, closing_home_price),
                closing_away_price = COALESCE(?, closing_away_price),
                actual_result = COALESCE(?, actual_result)
            WHERE as_of_date = ? AND event_id = ? AND side = ?
            """,
            (close_line, close_price, hp, ap, actual, AS_OF_DATE, event_id, side),
        )
        imported += cur.rowcount

    rows = conn.execute(
        """
        SELECT rowid, market, away_canon, home_canon, side, price, market_line,
               closing_line, closing_home_price, closing_away_price, actual_result
        FROM paper_trades_ewma_eval
        WHERE as_of_date = ?
        """,
        (AS_OF_DATE,),
    ).fetchall()

    for rowid, market, away_c, home_c, side, price, mkt_line, close_line, hp, ap, actual in rows:
        side_low = (side or "").strip().lower()
        no_vig_close_p = None
        vig_free_clv = None
        clv_pts = None
        grade = "PENDING"
        pnl = None

        close_price = resolve_side_price(
            market,
            side,
            away_c,
            home_c,
            float(hp) if hp is not None else None,
            float(ap) if ap is not None else None,
        )

        if hp is not None and ap is not None and close_price is not None:
            p_h, p_a = implied_prob(float(hp)), implied_prob(float(ap))
            denom = p_h + p_a
            if denom > 0:
                if (market or "").strip().lower() in ("totals", "total"):
                    no_vig_close_p = (p_h / denom) if side_low == "over" else (p_a / denom)
                else:
                    no_vig_close_p = (p_h / denom) if close_price == float(hp) else (p_a / denom)

        if close_line is not None and mkt_line is not None:
            mkt_f, cls_f = float(mkt_line), float(close_line)
            if side_low == "under":
                clv_pts = round(mkt_f - cls_f, 2)
            elif side_low == "over":
                clv_pts = round(cls_f - mkt_f, 2)
            else:
                clv_pts = round(mkt_f - cls_f, 2) if mkt_f > 0 else round(cls_f - mkt_f, 2)

        if no_vig_close_p is not None and price is not None:
            open_dec = american_to_decimal(float(price))
            vig_free_clv = round((no_vig_close_p * open_dec - 1.0) * 100.0, 2)

        if actual is not None and mkt_line is not None and price is not None:
            mkt_f, act_f, odds_f = float(mkt_line), float(actual), float(price)
            if side_low == "under":
                diff = mkt_f - act_f
            elif side_low == "over":
                diff = act_f - mkt_f
            else:
                diff = act_f + mkt_f

            if diff > 0:
                grade, pnl = "WIN", round(american_profit_per_unit(odds_f), 4)
            elif diff < 0:
                grade, pnl = "LOSS", -1.0
            else:
                grade, pnl = "PUSH", 0.0

        conn.execute(
            """
            UPDATE paper_trades_ewma_eval
            SET closing_price = COALESCE(?, closing_price),
                closing_no_vig_prob = ?,
                vig_free_clv = ?,
                clv_pts = ?,
                grade = ?,
                realized_pnl = ?
            WHERE rowid = ?
            """,
            (close_price, no_vig_close_p, vig_free_clv, clv_pts, grade, pnl, rowid),
        )

    conn.commit()

print(
    f"Migrated schema, matched {imported} CSV row(s) "
    f"(unmapped price rows: {unmapped_prices}), and refreshed CLV/grades for {AS_OF_DATE}."
)
