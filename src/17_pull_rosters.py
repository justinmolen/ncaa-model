"""Download rosters, player season stats, recruits and transfers (about 20 API calls).

    python src/17_pull_rosters.py

Saved files are skipped, so it is safe to re-run.
"""
import gzip
import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

OUT = Path("data/raw/cbbd_rosters")
CAPS = {500, 1000, 1500, 3000, 5000, 10000}  # exactly this many rows may be cut off


def get(key, path, name, **params):
    dest = OUT / f"{name}.json.gz"
    if dest.exists():
        return json.loads(gzip.decompress(dest.read_bytes()))
    resp = requests.get(
        f"https://api.collegebasketballdata.com/{path}",
        params=params,
        headers={"Authorization": f"Bearer {key}"},
        timeout=180,
    )
    if not resp.ok:
        print(f"{name}: HTTP {resp.status_code} {resp.text[:200]}")
        return []
    rows = resp.json()
    OUT.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(gzip.compress(json.dumps(rows).encode()))
    print(f"{name}: {len(rows)} rows")
    return rows


def main():
    load_dotenv()
    key = os.getenv("CBBD_API_KEY")
    if not key:
        sys.exit("Add CBBD_API_KEY=... to your .env file first.")

    for season in range(2023, 2028):
        rows = get(key, "stats/player/season", f"stats_{season}", season=season)
        if len(rows) in CAPS:  # fetch again one conference at a time
            for conf in get(key, "conferences", "conferences"):
                code = conf.get("abbreviation")
                if code:
                    get(key, "stats/player/season", f"stats_{season}_{code.replace('/', '-')}",
                        season=season, conference=code)
    for season in range(2024, 2028):
        get(key, "teams/roster", f"roster_{season}", season=season)
    for year in range(2023, 2028):
        get(key, "recruiting/players", f"recruits_{year}", year=year)
        get(key, "recruiting/portal", f"portal_{year}", year=year)


if __name__ == "__main__":
    main()
