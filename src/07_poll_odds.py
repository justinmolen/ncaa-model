import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv
import requests

load_dotenv()
API_KEY = os.getenv("ODDS_API_KEY")
DB_PATH = Path("data/ncaab.db")

if not API_KEY or API_KEY == "your_key_here":
    raise RuntimeError("Set a valid ODDS_API_KEY in .env before polling.")

url = "https://api.the-odds-api.com/v4/sports/basketball_ncaab/odds"
params = {
    "apiKey": API_KEY,
    "regions": "us",
    "markets": "spreads,totals,h2h",
    "oddsFormat": "american",
}

resp = requests.get(url, params=params, timeout=30)
resp.raise_for_status()
events = resp.json()

captured_at = datetime.now(timezone.utc).isoformat()
rows_to_insert = []

for ev in events:
    event_id = ev.get("id")
    commence_time = ev.get("commence_time")
    home_team = ev.get("home_team")
    away_team = ev.get("away_team")

    for book in ev.get("bookmakers", []):
        book_key = book.get("key")
        for market in book.get("markets", []):
            m_key = market.get("key")
            for outcome in market.get("outcomes", []):
                rows_to_insert.append((
                    captured_at,
                    event_id,
                    commence_time,
                    away_team,
                    home_team,
                    book_key,
                    m_key,
                    outcome.get("name"),
                    outcome.get("point"),
                    outcome.get("price"),
                ))

with sqlite3.connect(DB_PATH) as conn:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS odds_snapshots (
            captured_at TEXT,
            event_id TEXT,
            commence_time TEXT,
            away_team TEXT,
            home_team TEXT,
            bookmaker TEXT,
            market TEXT,
            outcome_name TEXT,
            point REAL,
            price INTEGER
        )
    """)
    conn.executemany(
        "INSERT INTO odds_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows_to_insert,
    )

print(f"Captured {len(rows_to_insert)} odds rows across {len(events)} games at {captured_at}")
print("Remaining requests header:", resp.headers.get("x-requests-remaining"))
print("Used requests header:     ", resp.headers.get("x-requests-used"))
