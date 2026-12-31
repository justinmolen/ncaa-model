"""Is any of tomorrow's games still waiting for an opening total? Uses no odds credits.

    python src/34_waiting_games.py    # exit code 0: pull now, 10: nothing to pull for

Reads the free list of games and compares it with the totals already saved. It also
notes when each game was first listed. Any error means "pull", so a fault here can
cost a credit but never an opener.
"""
import os
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

DB_PATH = Path("data/ncaab.db")
EASTERN = ZoneInfo("America/New_York")
URL = "https://api.the-odds-api.com/v4/sports/basketball_ncaab/events"
BOOKS = {"draftkings", "fanduel"}
GRACE = timedelta(hours=3)  # how long to keep pulling for the second book after the first
SKIP = 10


def utc(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def waiting(events, saved, now):
    """Tomorrow's listed games with no saved total, or with one book's only recently.

    saved: event id -> {book: first time its total was saved}
    """
    tomorrow = now.astimezone(EASTERN).date() + timedelta(days=1)
    out = []
    for e in events:
        if utc(e["commence_time"]).astimezone(EASTERN).date() != tomorrow:
            continue
        books = saved.get(e["id"], {})
        if not books or (set(books) != BOOKS and now - min(books.values()) < GRACE):
            out.append(e["id"])
    return out


def saved_totals(conn):
    saved = {}
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'odds_snapshots'").fetchone():
        for event, book, at in conn.execute(
                "SELECT event_id, bookmaker, min(captured_at) FROM odds_snapshots WHERE market = 'totals' "
                "AND bookmaker IN ('draftkings', 'fanduel') GROUP BY event_id, bookmaker"):
            saved.setdefault(event, {})[book] = utc(at)
    return saved


def note_listed(conn, events, now):
    conn.execute("CREATE TABLE IF NOT EXISTS first_listed (event_id TEXT PRIMARY KEY, "
                 "commence_time TEXT, away_team TEXT, home_team TEXT, listed_at TEXT)")
    conn.executemany("INSERT OR IGNORE INTO first_listed VALUES (?, ?, ?, ?, ?)",
                     [(e["id"], e["commence_time"], e.get("away_team"), e.get("home_team"),
                       now.isoformat(timespec="seconds")) for e in events])


def main():
    now = datetime.now(timezone.utc)
    try:
        import requests
        from dotenv import load_dotenv
        load_dotenv()
        resp = requests.get(URL, params={"apiKey": os.environ["ODDS_API_KEY"]}, timeout=30)
        resp.raise_for_status()
        events = resp.json()
        with sqlite3.connect(DB_PATH, timeout=30) as conn:
            note_listed(conn, events, now)
            left = waiting(events, saved_totals(conn), now)
    except Exception as err:  # only the type: the full error would print the key
        print(f"Waiting games: check failed ({type(err).__name__}), so pulling anyway")
        return 0
    print(f"Waiting games: {len(left)} of tomorrow's still need a total "
          f"(list cost {resp.headers.get('x-requests-last')})")
    return 0 if left else SKIP


if __name__ == "__main__":
    sys.exit(main())
