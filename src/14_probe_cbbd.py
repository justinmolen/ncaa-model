"""Check what CollegeBasketballData returns. Uses 9 API calls.

Needs CBBD_API_KEY in .env (free key: https://collegebasketballdata.com/key).
Saves raw responses to data/raw/cbbd_probe/.
"""
import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()
KEY = os.getenv("CBBD_API_KEY")
if not KEY:
    sys.exit("Add CBBD_API_KEY=... to your .env file first.")

OUT = Path("data/raw/cbbd_probe")
OUT.mkdir(parents=True, exist_ok=True)

for season in (2024, 2025, 2026):  # season = year it ends
    window = {
        "season": season,
        "startDateRange": f"{season}-01-10T00:00:00Z",
        "endDateRange": f"{season}-01-11T23:59:59Z",
    }
    for path in ("games", "games/teams", "lines"):
        resp = requests.get(
            f"https://api.collegebasketballdata.com/{path}",
            params=window,
            headers={"Authorization": f"Bearer {KEY}"},
            timeout=60,
        )
        print(f"\n== {season} /{path}: HTTP {resp.status_code}")
        if not resp.ok:
            print(resp.text[:300])
            continue
        data = resp.json()
        (OUT / f"{season}_{path.replace('/', '_')}.json").write_text(json.dumps(data))
        print(f"rows: {len(data)}")
        if data and season == 2026:
            print(json.dumps(data[0])[:1500])
