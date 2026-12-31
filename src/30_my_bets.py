"""Your real bets, kept apart from the paper picks. No API calls.

    python src/30_my_bets.py add 2026-12-30 Memphis spread -17.5 -110
    python src/30_my_bets.py add 2026-12-29 "Arizona State" over 147.5 -110
    python src/30_my_bets.py                 # grade and show
    python src/30_my_bets.py delete 2        # remove bet number 2

Saved in data/my_bets.csv. Bets are graded once the daily run has the score.
"""
import importlib
import sys
from pathlib import Path

import pandas as pd

picks = importlib.import_module("19_daily_picks")
BETS = Path("data/my_bets.csv")
COLS = ["date", "game_id", "game", "team", "market", "line", "price", "units",
        "closing", "clv", "result", "profit"]


def games_by_id():
    return {g["id"]: g for g in picks.bt.load(picks.SEASON, "games")}


def find_game(day, team):
    day, key = pd.Timestamp(day).date(), picks.team_key(team)
    for g in games_by_id().values():
        if (pd.Timestamp(g["startDate"]).tz_convert("America/New_York").date() == day
                and key in (picks.team_key(g["homeTeam"]), picks.team_key(g["awayTeam"]))):
            return g
    sys.exit(f"No downloaded game for {team} on {day}. Check the spelling and the date.")


def read():
    bets = pd.read_csv(BETS) if BETS.exists() else pd.DataFrame(columns=COLS)
    return bets.astype({"result": object})


def add(day, team, market, line, price=-110, units=1):
    market = market.lower()
    if market not in ("spread", "over", "under"):
        sys.exit("The type must be spread, over or under.")
    g = find_game(day, team)
    bets = read()
    if ((bets.game_id == g["id"]) & (bets.market == market)).any():
        sys.exit("That bet is already saved.")
    row = dict(date=day, game_id=g["id"], game=f"{g['awayTeam']} at {g['homeTeam']}", team=team,
               market=market, line=float(line), price=int(price), units=float(units))
    bets = pd.concat([bets, pd.DataFrame([row], columns=COLS)], ignore_index=True) \
        if len(bets) else pd.DataFrame([row], columns=COLS)
    BETS.parent.mkdir(exist_ok=True)
    bets.to_csv(BETS, index=False)


def grade(bets):
    games = games_by_id()
    lines = {r["gameId"]: r.get("lines") or [] for r in picks.bt.load(picks.SEASON, "lines")}
    for i, b in bets.iterrows():
        g = games.get(b.game_id)
        if pd.notna(b.result) or not g or g.get("status") != "final":
            continue
        quotes = [x for x in lines.get(b.game_id, []) if not picks.bt.bad_quote(x)]
        if b.market == "spread":
            sign = 1 if picks.team_key(b.team) == picks.team_key(g["homeTeam"]) else -1
            margin = sign * (g["homePoints"] - g["awayPoints"]) + b.line
            closing = sign * picks.bt.median(x.get("spread") for x in quotes)
            clv = b.line - closing
        else:
            way = 1 if b.market == "over" else -1
            margin = way * (g["homePoints"] + g["awayPoints"] - b.line)
            closing = picks.bt.median(x.get("overUnder") for x in quotes)
            clv = way * (closing - b.line)
        result = "win" if margin > 0 else "loss" if margin < 0 else "push"
        pays = b.price / 100 if b.price > 0 else 100 / -b.price
        bets.loc[i, ["result", "closing", "clv"]] = [result, closing, clv]
        bets.loc[i, "profit"] = round(b.units * {"win": pays, "loss": -1, "push": 0}[result], 2)
    return bets


def rows(bets):
    """Readable table rows, numbered for deleting."""
    out = []
    for i, b in enumerate(bets.itertuples(), 1):
        pick = f"{b.team} {b.line:+g}" if b.market == "spread" else f"{b.market.title()} {b.line:g}"
        out.append([i, b.date, b.game, pick, f"{int(b.price):+d}",
                    b.result if pd.notna(b.result) else "open",
                    f"{round(float(b.clv), 1) + 0.0:+.1f}" if pd.notna(b.clv) else "-"])
    return out


def summary(bets):
    d = bets[bets.result.notna()]
    if not len(d):
        return "No graded bets yet."
    w, l, p = ((d.result == r).sum() for r in ("win", "loss", "push"))
    clv = d.clv.astype(float).dropna()
    return (f"Your bets: {w}-{l}-{p}, {d.profit.astype(float).sum():+.2f} units"
            + (f", average CLV {clv.mean():+.2f} pts" if len(clv) else ""))


def main():
    command, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("show", [])
    if command == "add":
        if len(args) < 4:
            sys.exit("Use: add DATE TEAM spread|over|under LINE [PRICE] [UNITS]")
        add(*args)
    elif command == "delete":
        bets = read()
        if len(args) != 1 or not args[0].isdigit() or not 1 <= int(args[0]) <= len(bets):
            sys.exit(f"Give a bet number from 1 to {len(bets)}.")
        bets.drop(bets.index[int(args[0]) - 1]).to_csv(BETS, index=False)
    bets = read()
    if len(bets):
        bets = grade(bets)
        bets.to_csv(BETS, index=False)
    for r in rows(bets):
        print(f"{r[0]:2d}. {r[1]}  {r[2]}: {r[3]} ({r[4]})  {r[5]}  CLV {r[6]}")
    print(summary(bets))


if __name__ == "__main__":
    main()
