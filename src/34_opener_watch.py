"""Catch opening totals by watching for new games instead of guessing the time.

    python src/34_opener_watch.py            # one check: run it every 15 minutes
    python src/34_opener_watch.py report     # when lines opened, by day of the week

Each check asks DraftKings and FanDuel only for games neither has shown us yet. The
odds service does not charge for an empty answer, so a check costs nothing until a
new line is up, then 1 credit for all the new ones.
"""
import os
import sqlite3
import sys
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv

DB_PATH = Path("data/ncaab.db")
EASTERN = ZoneInfo("America/New_York")
SPORT = "https://api.the-odds-api.com/v4/sports/basketball_ncaab"
BOOKS = ("draftkings", "fanduel")
DAILY_CAP = 8       # most credits one Eastern day may spend here
PER_DAY_KEPT = 8    # credits left alone for each remaining day of the month
ONTIME = timedelta(minutes=20)  # checks further apart than this can't date an opener


def tables(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS odds_snapshots (captured_at TEXT, event_id TEXT,
        commence_time TEXT, away_team TEXT, home_team TEXT, bookmaker TEXT, market TEXT,
        outcome_name TEXT, point REAL, price INTEGER)""")
    # every check, and what it cost
    conn.execute("""CREATE TABLE IF NOT EXISTS opener_checks (checked_at TEXT, listed INTEGER,
        asked INTEGER, found INTEGER, cost INTEGER, remaining INTEGER)""")
    # previous_check to found_at brackets when the line went up
    conn.execute("""CREATE TABLE IF NOT EXISTS openers (event_id TEXT, bookmaker TEXT,
        commence_time TEXT, away_team TEXT, home_team TEXT, previous_check TEXT, found_at TEXT,
        point REAL, PRIMARY KEY (event_id, bookmaker))""")


def get(path, key, **params):
    try:
        resp = requests.get(f"{SPORT}/{path}", params={"apiKey": key, **params}, timeout=30)
    except requests.RequestException as err:  # the full error would print the key
        sys.exit(f"Could not reach the odds service: {type(err).__name__}")
    if not resp.ok:
        sys.exit(f"The odds service answered HTTP {resp.status_code}")
    return resp


def number(resp, name):
    value = resp.headers.get(name)
    return int(float(value)) if value not in (None, "") else None


def days_left(now):
    """Days to the end of the month, today included (credits refill monthly)."""
    first = (now.replace(day=1) + timedelta(days=32)).replace(day=1)
    return (first.date() - now.date()).days


def check(conn, key, now):
    local = now.astimezone(EASTERN)
    stamp = now.isoformat(timespec="seconds")
    previous = conn.execute("SELECT max(checked_at) FROM opener_checks WHERE asked > 0").fetchone()[0]
    listing = get("events", key)  # free
    left = number(listing, "x-requests-remaining")
    ahead = {e["id"]: e for e in listing.json()
             if datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) > now}
    marks = ",".join("?" * len(BOOKS))
    known = {r[0] for r in conn.execute(
        f"SELECT DISTINCT event_id FROM odds_snapshots WHERE market = 'totals' AND bookmaker IN ({marks})", BOOKS)}
    missing = [i for i in ahead if i not in known]

    midnight = datetime.combine(local.date(), time(0), EASTERN).astimezone(timezone.utc)
    spent = conn.execute("SELECT coalesce(sum(cost), 0) FROM opener_checks WHERE checked_at >= ?",
                         (midnight.isoformat(timespec="seconds"),)).fetchone()[0]
    stop = ("daily credit cap reached" if spent >= DAILY_CAP else
            "saving credits for the scheduled pulls"
            if left is not None and left <= PER_DAY_KEPT * days_left(local) else "")
    if stop or not missing:
        conn.execute("INSERT INTO opener_checks VALUES (?, ?, 0, 0, 0, ?)", (stamp, len(ahead), left))
        return stop or "no games waiting for a line"

    resp = get("odds", key, bookmakers=",".join(BOOKS), markets="totals", oddsFormat="american",
               eventIds=",".join(missing))
    cost = number(resp, "x-requests-last")
    left = number(resp, "x-requests-remaining")
    waiting, found = set(missing), set()
    for ev in resp.json():
        if ev["id"] not in waiting:  # in case the id filter is ignored
            continue
        for book in ev.get("bookmakers", []):
            for market in book.get("markets", []):
                if market["key"] != "totals" or book["key"] not in BOOKS:
                    continue
                for o in market["outcomes"]:
                    conn.execute("INSERT INTO odds_snapshots VALUES (?,?,?,?,?,?,?,?,?,?)",
                                 (stamp, ev["id"], ev["commence_time"], ev["away_team"], ev["home_team"],
                                  book["key"], "totals", o["name"], o.get("point"), o.get("price")))
                conn.execute("INSERT OR IGNORE INTO openers VALUES (?,?,?,?,?,?,?,?)",
                             (ev["id"], book["key"], ev["commence_time"], ev["away_team"],
                              ev["home_team"], previous, stamp, market["outcomes"][0].get("point")))
                found.add(ev["id"])
    conn.execute("INSERT INTO opener_checks VALUES (?, ?, ?, ?, ?, ?)",
                 (stamp, len(ahead), len(missing), len(found), 1 if cost is None else cost, left))
    return f"{len(found)} new openers from {len(missing)} waiting games, cost {cost}, {left} credits left"


def report(conn):
    """First sighting of each game, using only checks close enough together to date it."""
    seen = {}
    for event, tip, before, at in conn.execute(
            "SELECT event_id, commence_time, previous_check, min(found_at) FROM openers GROUP BY event_id"):
        found = datetime.fromisoformat(at).astimezone(EASTERN)
        day = datetime.fromisoformat(tip.replace("Z", "+00:00")).astimezone(EASTERN).date()
        dated = before and found - datetime.fromisoformat(before) <= ONTIME
        seen.setdefault((day.weekday(), f"{day:%A}"), []).append((day, found, dated))
    if not seen:
        return "No openers caught yet."
    lines = ["Game day    Slates  Games  Dated  10% up by      Half up by     90% up by"]
    for (_, name), rows in sorted(seen.items()):
        # hours before midnight at the start of game day, so slates of different weeks line up
        early = sorted((f - datetime.combine(d, time(0), EASTERN)).total_seconds() for d, f, ok in rows if ok)
        cells = []
        for q in (0.1, 0.5, 0.9):
            if early:
                back = timedelta(seconds=early[min(int(q * len(early)), len(early) - 1)])
                when = datetime(2024, 1, 1) + timedelta(days=["Monday", "Tuesday", "Wednesday", "Thursday",
                                                              "Friday", "Saturday", "Sunday"].index(name)) + back
                cells.append(f"{when:%a %I:%M %p}")
            else:
                cells.append("-")
        lines.append(f"{name:11s} {len({d for d, _, _ in rows}):6d} {len(rows):6d} {len(early):6d}  "
                     + "  ".join(f"{c:13s}" for c in cells))
    paid = conn.execute("SELECT count(*), sum(cost) FROM opener_checks").fetchone()
    lines.append(f"{paid[0]} checks, {paid[1] or 0} credits spent. Times are Eastern.")
    return "\n".join(lines)


def main():
    with sqlite3.connect(DB_PATH, timeout=30) as conn:
        tables(conn)
        if sys.argv[1:] == ["report"]:
            print(report(conn))
            return
        load_dotenv()
        key = os.getenv("ODDS_API_KEY")
        if not key or key == "your_key_here":
            sys.exit("Set a valid ODDS_API_KEY in .env first.")
        print("Opener watch:", check(conn, key, datetime.now(timezone.utc)))


if __name__ == "__main__":
    main()
