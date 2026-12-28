import sqlite3
import pandas as pd
from rapidfuzz import fuzz, process

DB_PATH = "data/ncaab.db"

with sqlite3.connect(DB_PATH) as conn:
    games = pd.read_sql("SELECT team1, team2 FROM games_backtest_d1", conn)
    odds = pd.read_sql(
        "SELECT DISTINCT event_id, commence_time, away_team, home_team FROM odds_snapshots",
        conn,
    )

torvik_teams = sorted(set(games["team1"]).union(set(games["team2"])))
odds_teams = sorted(set(odds["away_team"]).union(set(odds["home_team"])))

rows = []
for name in odds_teams:
    match, score, _ = process.extractOne(name, torvik_teams, scorer=fuzz.WRatio)
    rows.append({
        "odds_name": name,
        "torvik_match": match,
        "score": round(score, 1),
        "needs_review": score < 90,
    })

mapping = pd.DataFrame(rows).sort_values(["needs_review", "score", "odds_name"], ascending=[False, True, True])
print(mapping.to_string(index=False))

with sqlite3.connect(DB_PATH) as conn:
    mapping.to_sql("team_map_candidates", conn, if_exists="replace", index=False)
