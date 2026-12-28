from __future__ import annotations
import sqlite3
from dataclasses import dataclass

@dataclass(frozen=True)
class PitRating:
    team: str
    as_of_date: str
    off_rating: float
    def_rating: float
    net_rating: float
    sos_net: float
    adj_net: float

def compute_adj_net(
    off_rating: float,
    def_rating: float,
    sos_net: float,
    sos_mean: float = 0.0,
    alpha: float = 0.50,
    net_rating: float | None = None,
) -> float:
    base_net = (off_rating - def_rating) if net_rating is None else net_rating
    return base_net + alpha * (sos_net - sos_mean)

def load_pit_ratings(
    conn: sqlite3.Connection,
    game_date: str,
    alpha: float = 0.50,
    as_of_col: str = "as_of_date",
) -> dict[str, PitRating]:
    """
    Point-in-time loader: picks the latest sos_board_rankings snapshot
    with as_of_date <= game_date for each team, then centers sos_net
    within that snapshot's D1 board before computing adj_net.
    """
    rows = conn.execute(
        f"""
        WITH ranked AS (
            SELECT
                team_canon,
                {as_of_col} AS snap_date,
                off_rating,
                def_rating,
                net_rating,
                sos_net,
                ROW_NUMBER() OVER (
                    PARTITION BY team_canon
                    ORDER BY {as_of_col} DESC
                ) AS rn
            FROM sos_board_rankings
            WHERE {as_of_col} <= ?
              AND off_rating IS NOT NULL
              AND def_rating IS NOT NULL
              AND sos_net IS NOT NULL
        )
        SELECT team_canon, snap_date, off_rating, def_rating, net_rating, sos_net
        FROM ranked
        WHERE rn = 1
        """,
        (game_date,),
    ).fetchall()

    if not rows:
        return {}

    sos_vals = [float(r[5]) for r in rows]
    sos_mean = sum(sos_vals) / len(sos_vals)

    out: dict[str, PitRating] = {}
    for team, snap_date, off_r, def_r, net_r, sos_n in rows:
        off_f = float(off_r)
        def_f = float(def_r)
        net_f = float(net_r) if net_r is not None else (off_f - def_f)
        sos_f = float(sos_n)
        adj = compute_adj_net(
            off_rating=off_f,
            def_rating=def_f,
            sos_net=sos_f,
            sos_mean=sos_mean,
            alpha=alpha,
            net_rating=net_f,
        )
        out[team] = PitRating(
            team=team,
            as_of_date=snap_date,
            off_rating=off_f,
            def_rating=def_f,
            net_rating=net_f,
            sos_net=sos_f,
            adj_net=adj,
        )
    return out
