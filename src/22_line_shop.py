"""Find books offering a better spread than the market, and show who is out.

    python src/07_poll_odds.py      # fresh prices
    python src/22_line_shop.py      # no API calls

"MODEL AGREES" marks a side our logged model number also likes by 2+ points.
In backtests of opening lines that combination did better than the line gap alone.

Optional: list absent players in data/injuries.csv with the header team,player
"""
import argparse
import importlib
import sqlite3
from datetime import timedelta
from pathlib import Path

import pandas as pd

picks = importlib.import_module("19_daily_picks")
bt = picks.bt
INJURIES = Path("data/injuries.csv")


def player_shares():
    """(team key, player name) -> share of the team's available minutes this season."""
    rows = picks.pre.load(f"stats_{picks.SEASON}")
    team_total = {}
    for x in rows:
        team_total[x["team"]] = team_total.get(x["team"], 0) + (x["minutes"] or 0)
    return {(picks.team_key(x["team"]), x["name"].lower()):
            (x["name"], 5 * (x["minutes"] or 0) / team_total[x["team"]], x["points"] or 0, x["games"] or 0)
            for x in rows if team_total[x["team"]]}


def outs(team, shares):
    if not INJURIES.exists():
        return []
    listed = pd.read_csv(INJURIES, skipinitialspace=True).dropna()
    out = []
    for r in listed.itertuples():
        if picks.team_key(r.team) != team:
            continue
        hits = [v for (t, n), v in shares.items() if t == team and r.player.strip().lower() in n]
        if len(hits) == 1:
            name, share, points, games = hits[0]
            out.append(f"{name} out: {share:.0%} of minutes, {points / max(games, 1):.1f} pts a game")
        else:
            out.append(f"{r.player}: {'no' if not hits else 'more than one'} match, check the spelling")
    return out


def model_margins():
    """(date, home key, away key) -> our home margin, from the picks log."""
    if not picks.LOG.exists():
        return {}
    out = {}
    for r in pd.read_csv(picks.LOG).itertuples():
        day = pd.Timestamp(r.tipoff).tz_convert("America/New_York").date()
        home, away = picks.team_key(r.home), picks.team_key(r.away)
        out[day, home, away] = r.model_margin
        out[day, away, home] = -r.model_margin  # neutral sites can be listed either way
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--min-edge", type=float, default=1.5, help="points better than the median book")
    p.add_argument("--now", help="pretend this is the current time (testing)")
    args = p.parse_args()
    now = pd.Timestamp(args.now, tz="UTC") if args.now else pd.Timestamp.now(tz="UTC")
    with sqlite3.connect(picks.ODDS_DB) as conn:
        odds = pd.read_sql("select captured_at, event_id, commence_time, home_team, away_team, "
                           "bookmaker, outcome_name, point, price from odds_snapshots "
                           "where market = 'spreads'", conn)
    odds["seen"] = pd.to_datetime(odds.captured_at, utc=True, format="ISO8601")
    odds["tip"] = pd.to_datetime(odds.commence_time, utc=True)
    odds = odds[(odds.seen == odds.seen.max()) & (odds.tip > now)]  # latest poll only
    if odds.empty or now - odds.seen.max() > timedelta(hours=2):
        print("Prices are missing or over 2 hours old. Run src/07_poll_odds.py first.")
        if odds.empty:
            return
    known = {picks.team_key(g[k]) for g in bt.load(picks.SEASON, "games") for k in ("homeTeam", "awayTeam")}
    shares = player_shares()
    models = model_margins()
    found = agreed = 0
    for _, event in odds.sort_values("tip").groupby("event_id", sort=False):
        first = event.iloc[0]
        lines = []
        home, away = (picks.odds_team(n, known) for n in (first.home_team, first.away_team))
        model = models.get((first.tip.tz_convert("America/New_York").date(), home, away))
        for team, rows in event.groupby("outcome_name"):
            if rows.bookmaker.nunique() < 4:  # too few books to call a consensus
                continue
            middle = rows.point.median()
            for r in rows[(rows.point - middle >= args.min_edge) & (rows.price >= -120)].itertuples():
                tag = ""
                if model is None:
                    tag = "  (no model number)"
                elif r.point + (model if team == first.home_team else -model) >= 2:
                    tag = "  << MODEL AGREES"
                    agreed += 1
                lines.append(f"  {team} {r.point:+g} ({int(r.price):+d}) at {r.bookmaker}; "
                             f"market {middle:+g}{tag}")
        notes = []
        for name in (first.away_team, first.home_team):
            notes += [f"  {n}" for n in outs(picks.odds_team(name, known), shares)]
        if lines or notes:
            found += bool(lines)
            tip = first.tip.tz_convert("America/New_York")
            print(f"\n{tip:%a %I:%M %p}  {first.away_team} at {first.home_team}")
            print("\n".join(lines + notes))
    print(f"\n{found} games with a book {args.min_edge:g}+ points better than the market; "
          f"{agreed} lines the model also likes (prices seen {(now - odds.seen.max()).total_seconds() / 3600:.1f}h ago).")


if __name__ == "__main__":
    main()
