"""Download dated Torvik rating snapshots and past schedules (raw files only).

Probe first:  python src/13_pull_torvik_archive.py --probe
Full season:  python src/13_pull_torvik_archive.py --start 2026-11-01 --end 2026-12-27
"""
import argparse
import gzip
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import requests

BASE = "https://barttorvik.com"
OUT = Path("data/raw/archive")


def fetch_json(url: str, dest: Path):
    """Return parsed JSON, using the saved copy if present. None if missing."""
    if dest.exists():
        body = dest.read_bytes()
    else:
        resp = requests.get(url, timeout=60)
        time.sleep(1.5)  # be polite to the server
        if resp.status_code == 404:
            print(f"MISSING  {url}")
            return None
        resp.raise_for_status()
        body = resp.content
    text = gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body
    try:
        data = json.loads(text)
    except ValueError:
        sys.exit(f"Not JSON from {url}. First bytes: {text[:200]!r}")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
    return data


def snapshot(day: date):
    name = f"{day:%Y%m%d}_team_results.json.gz"
    return fetch_json(f"{BASE}/timemachine/team_results/{name}", OUT / "ratings" / name)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--probe", action="store_true", help="fetch two dates and show their layout")
    p.add_argument("--start", type=date.fromisoformat)
    p.add_argument("--end", type=date.fromisoformat)
    p.add_argument("--seasons", type=int, nargs="*", default=[],
                   help="season-ending years whose schedules to save, e.g. 2025 2026")
    args = p.parse_args()

    if args.probe:
        for day in (date(2026, 11, 2), date(2026, 12, 20)):
            data = snapshot(day)
            if data:
                duke = next((r for r in data if "Duke" in json.dumps(r)), data[0])
                print(f"\n{day}: {len(data)} rows\n{json.dumps(duke)[:900]}")
        return

    for year in args.seasons:
        name = f"{year}_super_sked.json"
        if fetch_json(f"{BASE}/{name}", OUT / "sked" / name) is not None:
            print(f"saved {name}")

    if args.start and args.end:
        day, got, missing = args.start, 0, 0
        while day <= args.end:
            if snapshot(day) is None:
                missing += 1
            else:
                got += 1
            day += timedelta(days=1)
        print(f"Snapshots saved: {got}, missing: {missing}")


if __name__ == "__main__":
    main()
