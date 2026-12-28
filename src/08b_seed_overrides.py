import sqlite3
import pandas as pd

DB_PATH = "data/ncaab.db"

overrides = pd.DataFrame([
    {"odds_name": "Miami Hurricanes", "torvik_name": "Miami FL"},
    {"odds_name": "NC State Wolfpack", "torvik_name": "N.C. State"},
    {"odds_name": "Florida St Seminoles", "torvik_name": "Florida St."},
    {"odds_name": "San Diego St Aztecs", "torvik_name": "San Diego St."},
    {"odds_name": "Clemson Tigers", "torvik_name": "Clemson"},
    {"odds_name": "Syracuse Orange", "torvik_name": "Syracuse"},
    {"odds_name": "UCLA Bruins", "torvik_name": "UCLA"},
    {"odds_name": "Virginia Cavaliers", "torvik_name": "Virginia"},
])

with sqlite3.connect(DB_PATH) as conn:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS team_overrides (
            odds_name TEXT PRIMARY KEY,
            torvik_name TEXT NOT NULL
        )
    """)
    for _, r in overrides.iterrows():
        conn.execute(
            "INSERT OR REPLACE INTO team_overrides (odds_name, torvik_name) VALUES (?, ?)",
            (r["odds_name"], r["torvik_name"]),
        )

    torvik_teams = {
        t for (t,) in conn.execute(
            "SELECT team1 FROM games_backtest_d1 UNION SELECT team2 FROM games_backtest_d1"
        )
    }

missing = [n for n in overrides["torvik_name"] if n not in torvik_teams]
print("Overrides saved:", len(overrides))
print("Torvik names not yet in games_backtest_d1:", missing)
