import sqlite3
import pandas as pd

DB_PATH = "data/ncaab.db"
AS_OF_DATE = "2026-12-25"

with sqlite3.connect(DB_PATH) as conn:
    print("=== paper_trades (SDSU / UCLA) ===")
    pt = pd.read_sql_query(
        """
        SELECT rowid, captured_at, event_id, away_team, home_team, market, side,
               model_line, market_line, price, abs_edge
        FROM paper_trades
        WHERE away_team LIKE '%Diego%' OR home_team LIKE '%UCLA%'
           OR away_team LIKE '%UCLA%' OR home_team LIKE '%Diego%'
        """,
        conn,
    )
    print(pt.to_string(index=False))

    print("\n=== team_aliases (SDSU / UCLA) ===")
    aliases = pd.read_sql_query(
        """
        SELECT *
        FROM team_aliases
        WHERE raw_name LIKE '%Diego%' OR raw_name LIKE '%UCLA%'
           OR canon_name LIKE '%Diego%' OR canon_name LIKE '%UCLA%'
        """,
        conn,
    )
    print(aliases.to_string(index=False))

    print("\n=== sos_board_rankings (SDSU / UCLA) ===")
    sos = pd.read_sql_query(
        """
        SELECT *
        FROM sos_board_rankings
        WHERE as_of_date = ?
          AND (team_canon LIKE '%Diego%' OR team_canon LIKE '%UCLA%')
        """,
        conn,
        params=(AS_OF_DATE,),
    )
    print(sos.to_string(index=False))

    print("\n=== paper_trades_ewma_eval (SDSU / UCLA) ===")
    ev = pd.read_sql_query(
        """
        SELECT away_canon, home_canon, side, model_line, market_line,
               sos_adj_line, ewma_line, shrunk_line, edge_ev_pct,
               shrunk_edge_ev_pct, outlier_flag
        FROM paper_trades_ewma_eval
        WHERE as_of_date = ?
          AND away_canon LIKE '%Diego%' AND home_canon LIKE '%UCLA%'
        """,
        conn,
        params=(AS_OF_DATE,),
    )
    print(ev.to_string(index=False))
