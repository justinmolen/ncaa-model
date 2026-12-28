"""Download games, team box scores and lines from CollegeBasketballData.

    python src/15_pull_cbbd.py --seasons 2024 2025 2026 2027

Season = year it ends. Saved files are skipped, so it is safe to re-run.
Roughly 70 API calls per full season.
"""
import argparse
import gzip
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv

OUT = Path("data/raw/cbbd")
ENDPOINTS = ("games", "games/teams", "lines")
CAPS = {500, 1000, 1500, 3000}  # a result of exactly this size may be cut off
calls = 0


def fetch(key, season, path, start, end):
    """Rows for start..end inclusive, splitting the range if it looks truncated."""
    global calls
    dest = OUT / str(season) / f"{path.replace('/', '_')}_{start}_{end}.json.gz"
    if dest.exists():
        rows = json.loads(gzip.decompress(dest.read_bytes()))
    else:
        resp = requests.get(
            f"https://api.collegebasketballdata.com/{path}",
            params={
                "season": season,
                "startDateRange": f"{start}T00:00:00Z",
                "endDateRange": f"{end}T23:59:59Z",
            },
            headers={"Authorization": f"Bearer {key}"},
            timeout=120,
        )
        calls += 1
        if not resp.ok:
            sys.exit(f"HTTP {resp.status_code} on {path} {start}: {resp.text[:300]}")
        rows = resp.json()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(gzip.compress(json.dumps(rows).encode()))
    if len(rows) in CAPS:
        if start == end:
            print(f"WARNING: {path} {start} returned {len(rows)} rows, may be incomplete")
            return rows
        mid = start + (end - start) // 2
        return (fetch(key, season, path, start, mid)
                + fetch(key, season, path, mid + timedelta(days=1), end))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seasons", type=int, nargs="+", required=True)
    args = p.parse_args()
    load_dotenv()
    key = os.getenv("CBBD_API_KEY")
    if not key:
        sys.exit("Add CBBD_API_KEY=... to your .env file first.")

    yesterday = date.today() - timedelta(days=1)
    for season in args.seasons:
        start = date(season - 1, 11, 1)
        last = min(date(season, 4, 10), yesterday)
        totals = dict.fromkeys(ENDPOINTS, 0)
        while start <= last:
            end = min(start + timedelta(days=6), last)
            for path in ENDPOINTS:
                totals[path] += len(fetch(key, season, path, start, end))
            start = end + timedelta(days=1)
        print(f"{season}: {totals}")
    print(f"API calls used this run: {calls}")


if __name__ == "__main__":
    main()
