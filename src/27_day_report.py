"""One day's market lines beside the model's, with results. No API calls.

    python src/27_day_report.py                 # today
    python src/27_day_report.py 2026-12-29

Spreads are shown for the home team. Lines are the ones saved when each game was
logged. Scores come from already downloaded files, so a game shows "no score"
until a daily picks run has fetched it.
"""
import importlib
import sys

import numpy as np
import pandas as pd

picks = importlib.import_module("19_daily_picks")


def mark(side, result):
    """side, result: +1 home/over, -1 away/under."""
    value = side * result
    return "win" if value > 0 else "loss" if value < 0 else "push"


def main():
    day = pd.Timestamp(sys.argv[1]).date() if len(sys.argv) > 1 else \
        pd.Timestamp.now(tz="America/New_York").date()
    log = pd.read_csv(picks.LOG)
    log = log[pd.to_datetime(log.tipoff, utc=True).dt.tz_convert("America/New_York").dt.date == day]
    finals = {g["id"]: g for g in picks.bt.load(picks.SEASON, "games") if g.get("status") == "final"}
    record = {"spread": [], "total": []}
    for r in log.sort_values("tipoff").itertuples():
        g = finals.get(r.game_id)
        side = np.sign(r.model_margin - r.line)
        text = f"{r.away} at {r.home}\n   spread: market {-r.line:+g}, model {-r.model_margin:+.1f}"
        total = getattr(r, "total_line", np.nan)
        if pd.notna(total):
            text += f" | total: market {total:g}, model {r.model_total:.1f}"
        if g is None:
            print(text + "\n   no score yet")
            continue
        margin, points = g["homePoints"] - g["awayPoints"], g["homePoints"] + g["awayPoints"]
        record["spread"].append(mark(side, np.sign(margin - r.line)))
        text += (f"\n   final {g['awayPoints']}-{g['homePoints']}: model side "
                 f"({r.home if side > 0 else r.away}) {record['spread'][-1]}")
        if pd.notna(total):
            record["total"].append(mark(np.sign(r.model_total - total), np.sign(points - total)))
            text += f" | model {'over' if r.model_total > total else 'under'} {record['total'][-1]}"
        print(text)
    print(f"\n{len(log)} games logged for {day}.")
    for name, results in record.items():
        if results:
            print(f"Model's side on every {name}: {results.count('win')}-{results.count('loss')}"
                  f"-{results.count('push')} (win-loss-push)")


if __name__ == "__main__":
    main()
