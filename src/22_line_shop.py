"""Find books offering a better spread than the market, and show who is out.

    python src/07_poll_odds.py      # fresh prices
    python src/22_line_shop.py      # no API calls

"MODEL AGREES" marks a side our logged model number also likes by 2+ points.
In backtests of opening lines that combination did better than the line gap alone.

Lines flagged from fresh prices are saved once per game and side in
data/line_shop_log.csv, and graded on later runs after the games finish.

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
LOG = Path("data/line_shop_log.csv")
COLS = ["logged_at", "tipoff", "away", "home", "side", "team", "point", "price", "book", "market",
        "model_agrees", "closing_point", "clv", "result"]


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


def game_key(tip, home, away):
    return pd.Timestamp(tip).tz_convert("America/New_York").date(), picks.team_key(home), picks.team_key(away)


def read_log():
    log = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=COLS)
    return log.astype({"result": object, "model_agrees": object})


def grade(log):
    """Fill in results and closing lines from the downloaded games (no API calls)."""
    games = {}
    for g in picks.bt.load(picks.SEASON, "games"):
        games[g["id"]] = g
    lines = {r["gameId"]: r for r in picks.bt.load(picks.SEASON, "lines")}
    finished = {game_key(g["startDate"], g["homeTeam"], g["awayTeam"]): g
                for g in games.values() if g.get("status") == "final"}
    for i, r in log[log.result.isna()].iterrows():
        day, home, away = game_key(r.tipoff, r.home, r.away)
        g, flipped = finished.get((day, home, away)), False
        if g is None:  # neutral sites can be listed either way round
            g, flipped = finished.get((day, away, home)), True
        if g is None:
            continue
        sign = 1 if (r.side == "home") != flipped else -1  # +1: our team is CBBD's home team
        margin = sign * (g["homePoints"] - g["awayPoints"]) + r.point
        log.loc[i, "result"] = "win" if margin > 0 else "loss" if margin < 0 else "push"
        quotes = [x["spread"] for x in lines.get(g["id"], {}).get("lines") or []
                  if x.get("spread") is not None and not picks.bt.bad_quote(x)]
        if quotes:
            closing = sign * picks.bt.median(quotes)
            log.loc[i, "closing_point"], log.loc[i, "clv"] = closing, r.point - closing
    return log


def summary(log):
    for label, value in (("model agrees", True), ("model does not", False)):
        d = log[log.result.notna() & (log.model_agrees.astype(str) == str(value))]
        if len(d):
            w, l = (d.result == "win").sum(), (d.result == "loss").sum()
            clv = d.clv.astype(float).dropna()
            close = f", average CLV {clv.mean():+.2f} pts" if len(clv) else ""
            print(f"Line shop record, {label}: {w}-{l}{close}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--min-edge", type=float, default=1.5, help="points better than the median book")
    p.add_argument("--now", help="pretend this is the current time (testing)")
    args = p.parse_args()
    now = pd.Timestamp(args.now, tz="UTC") if args.now else pd.Timestamp.now(tz="UTC")
    log = grade(read_log())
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
            summary(log)
            return
    fresh = now - odds.seen.max() <= timedelta(hours=2)
    seen = {(game_key(r.tipoff, r.home, r.away), r.side) for r in log.itertuples()}
    new = []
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
                side = "home" if team == first.home_team else "away"
                agrees = None
                if model is not None:
                    agrees = bool(r.point + (model if side == "home" else -model) >= 2)
                key = game_key(first.tip, home, away), side
                if fresh and r.point - middle >= 1.5 and key not in seen:
                    seen.add(key)
                    new.append(dict(logged_at=now.isoformat(timespec="seconds"),
                                    tipoff=first.tip.isoformat(), away=away, home=home, side=side,
                                    team=team, point=r.point, price=int(r.price), book=r.bookmaker,
                                    market=middle, model_agrees=agrees))
                if model is None:
                    tag = "  (no model number)"
                elif agrees:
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

    if new:
        log = pd.concat([log, pd.DataFrame(new, columns=COLS)], ignore_index=True)
    if len(log):
        LOG.parent.mkdir(exist_ok=True)
        log.to_csv(LOG, index=False)
        print(f"{len(new)} new lines saved to {LOG}.")
    summary(log)


if __name__ == "__main__":
    main()
