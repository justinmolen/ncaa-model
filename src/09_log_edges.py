import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path("data/ncaab.db")
MIN_EDGE_PTS = 2.0
TARGET_BOOKS = {"draftkings", "fanduel"}

with sqlite3.connect(DB_PATH) as conn:
    games = pd.read_sql("SELECT * FROM games_backtest_d1", conn)
    odds = pd.read_sql("SELECT * FROM odds_snapshots", conn)
    overrides = dict(conn.execute("SELECT odds_name, torvik_name FROM team_overrides").fetchall())

t1_rows = games[["game_date", "team1", "t1_oe", "t1_de", "t1_tempo"]].rename(
    columns={"team1": "team", "t1_oe": "oe", "t1_de": "de", "t1_tempo": "tempo"}
)
t2_rows = games[["game_date", "team2", "t2_oe", "t2_de", "t2_tempo"]].rename(
    columns={"team2": "team", "t2_oe": "oe", "t2_de": "de", "t2_tempo": "tempo"}
)
ratings = (
    pd.concat([t1_rows, t2_rows], ignore_index=True)
    .sort_values("game_date")
    .groupby("team", as_index=False)
    .last()
)
rmap = ratings.set_index("team").to_dict("index")

avg_oe = ratings["oe"].mean()
avg_tempo = ratings["tempo"].mean()

latest_cap = odds["captured_at"].max()
snap = odds[odds["captured_at"] == latest_cap].copy()
snap["away_torvik"] = snap["away_team"].map(lambda x: overrides.get(x, x))
snap["home_torvik"] = snap["home_team"].map(lambda x: overrides.get(x, x))

evaluated = []
for (event_id, commence_time, away_t, home_t, book, market), grp in snap.groupby(
    ["event_id", "commence_time", "away_torvik", "home_torvik", "bookmaker", "market"]
):
    if away_t not in rmap or home_t not in rmap:
        continue
    ra, rh = rmap[away_t], rmap[home_t]
    exp_tempo = (ra["tempo"] * rh["tempo"]) / avg_tempo
    hca_home = 3.2
    pts_away = (ra["oe"] * rh["de"] / avg_oe) * exp_tempo / 100.0 - hca_home / 2.0
    pts_home = (rh["oe"] * ra["de"] / avg_oe) * exp_tempo / 100.0 + hca_home / 2.0

    model_home_margin = pts_home - pts_away
    model_total = pts_home + pts_away

    if market == "spreads":
        home_row = grp[grp["outcome_name"].map(lambda x: overrides.get(x, x)) == home_t]
        if home_row.empty:
            continue
        mkt_home_spread = float(home_row["point"].iloc[0])
        model_home_spread = -model_home_margin
        edge_home = mkt_home_spread - model_home_spread
        side = home_t if edge_home > 0 else away_t
        side_row = grp[grp["outcome_name"].map(lambda x: overrides.get(x, x)) == side]
        price = int(side_row["price"].iloc[0]) if not side_row.empty and pd.notna(side_row["price"].iloc[0]) else None
        evaluated.append((
            latest_cap, event_id, commence_time, away_t, home_t, book, market,
            side, round(model_home_spread, 2), mkt_home_spread, price, round(abs(edge_home), 2)
        ))
    elif market == "totals":
        over_row = grp[grp["outcome_name"].str.lower() == "over"]
        if over_row.empty:
            continue
        mkt_total = float(over_row["point"].iloc[0])
        diff = model_total - mkt_total
        side = "Over" if diff > 0 else "Under"
        side_row = grp[grp["outcome_name"].str.lower() == side.lower()]
        price = int(side_row["price"].iloc[0]) if not side_row.empty and pd.notna(side_row["price"].iloc[0]) else None
        evaluated.append((
            latest_cap, event_id, commence_time, away_t, home_t, book, market,
            side, round(model_total, 2), mkt_total, price, round(abs(diff), 2)
        ))

cols = [
    "captured_at", "event_id", "commence_time", "away_team", "home_team",
    "bookmaker", "market", "side", "model_line", "market_line", "price", "abs_edge"
]
edges_df = pd.DataFrame(evaluated, columns=cols)

with sqlite3.connect(DB_PATH) as conn:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS paper_trades (
            captured_at TEXT,
            event_id TEXT,
            commence_time TEXT,
            away_team TEXT,
            home_team TEXT,
            bookmaker TEXT,
            market TEXT,
            side TEXT,
            model_line REAL,
            market_line REAL,
            price INTEGER,
            abs_edge REAL,
            PRIMARY KEY (captured_at, event_id, bookmaker, market)
        )
    """)
    qual = edges_df[
        (edges_df["abs_edge"] >= MIN_EDGE_PTS)
        & (edges_df["bookmaker"].str.lower().isin(TARGET_BOOKS))
    ]
    for r in qual.itertuples(index=False):
        conn.execute(
            "INSERT OR IGNORE INTO paper_trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            tuple(r),
        )

print(f"Persisted {len(qual)}/{len(edges_df)} edges >= {MIN_EDGE_PTS} for {sorted(TARGET_BOOKS)} into paper_trades.")
