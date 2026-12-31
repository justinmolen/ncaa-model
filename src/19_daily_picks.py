"""Log paper picks for upcoming games and grade finished ones.

    python src/19_daily_picks.py          # about 9 API calls per run

Needs the data from 15_pull_cbbd.py and 17_pull_rosters.py.
Each game is logged once, the first time it has a line, and never revised.
Three rules under test, all on paper: model and spread differ by 6+ points, the
spread is predicted to move 0.75+, or the total is predicted to move 1.5+.
"""
import argparse
import gzip
import importlib
import json
import os
import re
import sqlite3
import unicodedata
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

bt = importlib.import_module("16_backtest_pit")
lm = importlib.import_module("26_line_model")
pre = importlib.import_module("18_backtest_preseason")
mv = importlib.import_module("21_backtest_line_movement")
SEASON, THRESHOLD, MOVE, TOTAL_MOVE = 2027, 6.0, 0.75, 1.5
LOG = Path("data/picks_log.csv")
TORVIK_URL = f"https://barttorvik.com/{SEASON}_super_sked.json"
TORVIK_FILE = Path(f"data/raw/{SEASON}_super_sked.json")
# Torvik spelling -> CollegeBasketballData spelling, after normalising
ALIASES = {
    "missvalleystate": "mississippivalleystate",
    "american": "americanuniversity",
    "appalachianstate": "appstate",
    "calbaptist": "californiabaptist",
    "calstbakersfield": "calstatebakersfield",
    "calstfullerton": "calstatefullerton",
    "calstnorthridge": "calstatenorthridge",
    "fiu": "floridainternational",
    "gramblingstate": "grambling",
    "iuindy": "iuindianapolis",
    "umkc": "kansascity",
    "liu": "longislanduniversity",
    "liubrooklyn": "longislanduniversity",
    "loyolamd": "loyolamaryland",
    "mcneesestate": "mcneese",
    "miamifl": "miami",
    "nichollsstate": "nicholls",
    "mississippi": "olemiss",
    "nebraskaomaha": "omaha",
    "penn": "pennsylvania",
    "queens": "queensuniversity",
    "samhoustonstate": "samhouston",
    "sanjosestate": "sanjosstate",
    "seattle": "seattleu",
    "southeasternlouisiana": "selouisiana",
    "uscupstate": "southcarolinaupstate",
    "stthomas": "stthomasminnesota",
    "texasamcorpuschris": "texasamcorpuschristi",
    "albany": "ualbany",
    "connecticut": "uconn",
    "illinoischicago": "uic",
    "louisianamonroe": "ulmonroe",
    "tennesseemartin": "utmartin",
}


def team_key(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\bst\.$", "state", s)
    s = re.sub(r"[^a-z0-9]", "", s)
    return ALIASES.get(s, s)


def torvik(offline):
    """Torvik's projected home margin, keyed by (date, home, away) in both orders."""
    if not offline:
        try:
            resp = requests.get(TORVIK_URL, timeout=60)
            resp.raise_for_status()
            resp.json()  # reject a browser-check page before overwriting
            TORVIK_FILE.write_bytes(resp.content)
        except (requests.RequestException, ValueError) as err:
            print(f"Torvik download failed, continuing without it: {err}")
            return {}
    if not TORVIK_FILE.exists():
        return {}
    out = {}
    for r in json.loads(TORVIK_FILE.read_text(encoding="utf-8")):
        try:
            day = pd.to_datetime(r[1], format="%m/%d/%y").date()
            margin = float(r[13]) - float(r[19])  # team in column 8 minus column 14
        except (ValueError, TypeError):
            continue
        a, b = team_key(str(r[8])), team_key(str(r[14]))
        out[day, a, b], out[day, b, a] = margin, -margin
    return out


ODDS_DB = Path("data/ncaab.db")
# Odds API names of the retail books we can bet at; other books only inform the market line
RETAIL = ("draftkings", "fanduel", "betmgm", "williamhill_us", "betrivers", "espnbet", "fanatics")


def odds_team(name, known):
    """Map an Odds API name such as 'Iowa St Cyclones' to our team key."""
    words = name.split()
    words = [words[0]] + ["State" if w in ("St", "St.") else w for w in words[1:]]
    # drop mascot words until a known school name is left (longest match wins)
    for n in range(len(words), 0, -1):
        key = team_key(" ".join(words[:n]))
        if key in known:
            return key


def best_prices(now, known):
    """Best saved retail spread and total per side, from each book's latest poll before now."""
    if not ODDS_DB.exists():
        return {}
    with sqlite3.connect(ODDS_DB) as conn:
        try:
            odds = pd.read_sql(
                "select captured_at, event_id, commence_time, home_team, away_team, bookmaker, "
                "outcome_name, market, point, price from odds_snapshots "
                "where market in ('spreads', 'totals')", conn)
        except pd.errors.DatabaseError:
            return {}
    if odds.empty:
        return {}
    odds["seen"] = pd.to_datetime(odds.captured_at, utc=True, format="ISO8601")
    odds["tip"] = pd.to_datetime(odds.commence_time, utc=True)
    odds = odds[(odds.seen <= now) & (odds.tip > now) & (now - odds.seen <= timedelta(hours=24))
                & odds.bookmaker.isin(RETAIL)]
    odds = odds.sort_values("seen").groupby(["event_id", "bookmaker", "market", "outcome_name"]).tail(1)
    out = {}
    for _, event in odds.groupby("event_id"):
        first = event.iloc[0]
        home, away = odds_team(first.home_team, known), odds_team(first.away_team, known)
        if not home or not away:
            continue
        day = first.tip.tz_convert("America/New_York").date()
        for name, rows in event.groupby("outcome_name"):
            if name in ("Over", "Under"):
                side = name.lower()
            else:
                side = "home" if name == first.home_team else "away"
            # most points (fewest for an over), then best price
            rows = rows.assign(value=-rows.point if side == "over" else rows.point)
            top = rows.sort_values(["value", "price"]).iloc[-1]
            out[day, home, away, side] = (float(top.point), int(top.price), top.bookmaker, top.seen)
    return out


def polled_lines(now, known, max_hours=3):
    """(date, home, away) -> (expected home margin, total, first total seen, when polled).

    From our own odds polls (some hold totals only), DraftKings first and the middle book otherwise. The first
    total only counts as an opener when a poll in the 3 hours before did not have it.
    """
    if not ODDS_DB.exists():
        return {}
    with sqlite3.connect(ODDS_DB) as conn:
        try:
            odds = pd.read_sql("select captured_at, event_id, commence_time, home_team, away_team, "
                               "bookmaker, market, outcome_name, point from odds_snapshots "
                               "where market in ('spreads', 'totals')", conn)
        except pd.errors.DatabaseError:
            return {}
        try:  # 34_opener_watch.py also looks for new games between the polls
            looked = [r[0] for r in conn.execute("select checked_at from opener_checks where asked > 0")]
        except sqlite3.OperationalError:
            looked = []
    if odds.empty:
        return {}
    odds["seen"] = pd.to_datetime(odds.captured_at, utc=True, format="ISO8601")
    odds["tip"] = pd.to_datetime(odds.commence_time, utc=True)
    odds = odds[odds.seen <= now]
    polls = sorted({*odds.seen, *(pd.Timestamp(t) for t in looked)})
    before = dict(zip(polls[1:], polls))
    odds = odds[(odds.tip > now) & (((odds.market == "totals") & (odds.outcome_name == "Over"))
                                    | ((odds.market == "spreads") & (odds.outcome_name == odds.home_team)))]

    def number(rows):
        dk = rows[rows.bookmaker == "draftkings"]
        return float((dk if len(dk) else rows).point.median())

    out = {}
    for _, event in odds.groupby("event_id"):
        first = event.iloc[0]
        home, away = odds_team(first.home_team, known), odds_team(first.away_team, known)
        fresh = event[now - event.seen <= timedelta(hours=max_hours)]
        if not home or not away or fresh.empty:
            continue
        # each market's latest poll, since some polls hold totals or new games only
        spreads, totals = (rows[rows.seen == rows.seen.max()]
                           for rows in (fresh[fresh.market == m] for m in ("spreads", "totals")))
        seen = event[event.market == "totals"]
        opener = np.nan
        if len(seen):
            start = seen.seen.min()
            if start in before and start - before[start] <= timedelta(hours=3):
                opener = number(seen[seen.seen == start])
        day = first.tip.tz_convert("America/New_York").date()
        total = number(totals) if len(totals) else np.nan
        spread = number(spreads) if len(spreads) else np.nan
        out[day, home, away] = (-spread, total, opener, fresh.seen.max())
        out[day, away, home] = (spread, total, opener, fresh.seen.max())  # neutral sites
    return out


def refresh(now, quick=False):
    """Re-download the last 10 and next 2 days into files that override older ones."""
    load_dotenv()
    key = os.environ["CBBD_API_KEY"]
    first, last = now.date() - timedelta(days=10), now.date() + timedelta(days=2)
    tag = "recent"
    finals = [g["startDate"][:10] for g in bt.load(SEASON, "games") if g.get("status") == "final"]
    if finals:  # after a long break, go back far enough to leave no gap
        first = min(first, pd.Timestamp(max(finals)).date())
    if quick:  # only upcoming games and their lines: 2 API calls
        first, tag = now.date(), "soon"
    for path in ("games", "lines") if quick else ("games", "games/teams", "lines"):
        rows, start = [], first
        while start <= last:
            end = min(start + timedelta(days=4), last)
            resp = requests.get(
                f"https://api.collegebasketballdata.com/{path}",
                params={"season": SEASON, "startDateRange": f"{start}T00:00:00Z",
                        "endDateRange": f"{end}T23:59:59Z"},
                headers={"Authorization": f"Bearer {key}"}, timeout=120)
            resp.raise_for_status()
            rows += resp.json()
            start = end + timedelta(days=1)
        dest = bt.RAW / str(SEASON) / f"{path.replace('/', '_')}_2999_{tag}.json.gz"
        if not quick and dest.exists():  # keep the games that are now older than this window
            saved = json.loads(gzip.decompress(dest.read_bytes()))
            rows = [r for r in saved if r["startDate"] < f"{first}T00:00:00"] + rows
        dest.write_bytes(gzip.compress(json.dumps(rows).encode()))
    if not quick:  # the full download replaces anything the light checks saved
        for old in (bt.RAW / str(SEASON)).glob("*_2999_soon.json.gz"):
            old.unlink()


def upcoming(now):
    games = {g["id"]: g for g in bt.load(SEASON, "games")}
    lines = {r["gameId"]: r.get("lines") or [] for r in bt.load(SEASON, "lines")}
    known = {team_key(g[k]) for g in games.values() for k in ("homeTeam", "awayTeam")}
    polled = polled_lines(now, known)
    files = (bt.RAW / str(SEASON)).glob("lines_*.json.gz")
    downloaded = pd.Timestamp(max((f.stat().st_mtime for f in files), default=0), unit="s", tz="UTC")
    rows = []
    for g in games.values():
        start = pd.Timestamp(g["startDate"])
        if not (now < start <= now + timedelta(days=2)):
            continue
        if not g["homeConference"] or not g["awayConference"] or g["status"] in ("cancelled", "postponed"):
            continue
        quotes = lines.get(g["id"], [])
        ls = [x for x in quotes if not bt.bad_quote(x)]
        spread = bt.median(x.get("spread") for x in ls)
        total, conflict = bt.median(x.get("overUnder") for x in ls), len(ls) < len(quotes)
        # our own poll can have a line before the game feed does, or a newer one
        day = start.tz_convert("America/New_York").date()
        own = polled.get((day, team_key(g["homeTeam"]), team_key(g["awayTeam"])))
        if own and (np.isnan(spread) or own[3] > downloaded):
            if not np.isnan(own[0]):
                spread, conflict = -own[0], False
            total = total if np.isnan(own[1]) else own[1]
        if np.isnan(spread) and np.isnan(total):
            continue
        rows.append(dict(
            season=SEASON, id=g["id"], day=start.tz_convert("America/New_York").date(),
            tipoff=start.isoformat(), home=g["homeTeamId"], away=g["awayTeamId"],
            home_name=g["homeTeam"], away_name=g["awayTeam"],
            site=0 if g["neutralSite"] else 1, hp=np.nan, ap=np.nan, poss=np.nan, pace=np.nan,
            line=-spread, open=-bt.median(x.get("spreadOpen") for x in ls),
            total=total, conflict=conflict, polled_open=own[2] if own else np.nan))
    return pd.DataFrame(rows)


def grade(log):
    done = bt.season_frame(SEASON).set_index("id")
    for i, r in log.iterrows():
        if r.game_id not in done.index:
            continue
        g = done.loc[r.game_id]
        if str(r.total_pick).startswith(("Over", "Under")) and pd.isna(r.total_result):
            way = 1 if r.total_pick.startswith("Over") else -1
            margin = way * ((g.hp + g.ap) - r.total_line)
            log.loc[i, "total_result"] = "win" if margin > 0 else "loss" if margin < 0 else "push"
            log.loc[i, "total_closing"] = g.total
        if pd.notna(r.result):
            continue
        side = 1 if r.pick_side == "home" else -1
        margin = side * ((g.hp - g.ap) - r.line)
        log.loc[i, "result"] = "win" if margin > 0 else "loss" if margin < 0 else "push"
        log.loc[i, "closing_line"] = g.close
        log.loc[i, "moved_toward_pick"] = side * (g.close - r.line)
    return log


def total_fields(r, game, prices):
    """Total columns for one upcoming game."""
    out = dict(total_line=r.total, model_total=round(r.model_total, 2), total_pick="",
               predicted_total_move=round(r.predicted_total_move, 2))
    move = r.predicted_total_move
    wild = abs(r.model_total - r.total) >= 15  # usually a bad line
    if pd.notna(move) and abs(move) >= TOTAL_MOVE and not wild and not r.conflict:
        side = "over" if move > 0 else "under"
        out["total_pick"] = f"{side.title()} {r.total:g}"
        found = prices.get((*game, side))
        if found:
            out.update(best_total_line=found[0], best_total_price=found[1], best_total_book=found[2])
    return out


def best_text(r):
    if pd.isna(r.get("best_book")):
        return "\n      no saved book price"
    return (f"\n      best: {r['best_line']:+g} ({r['best_price']:+d}) at {r['best_book']}, "
            f"seen {r['best_age_hours']:g}h ago")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--offline", action="store_true", help="use saved files only")
    p.add_argument("--quick", action="store_true", help="check for new lines only (2 API calls)")
    p.add_argument("--now", help="pretend this is the current time (testing)")
    args = p.parse_args()
    now = pd.Timestamp(args.now, tz="UTC") if args.now else pd.Timestamp.now(tz="UTC")
    if not args.offline:
        refresh(now, args.quick)

    cols = ["logged_at", "game_id", "tipoff", "away", "home", "model_margin", "line", "open_line",
            "gap", "pick_side", "pick", "qualifies", "closing_line", "moved_toward_pick", "result",
            "torvik_margin", "predicted_close", "predicted_move", "move_pick", "check_line",
            "best_line", "best_price", "best_book", "best_age_hours",
            "total_line", "model_total", "predicted_total_move", "total_pick",
            "best_total_line", "best_total_price", "best_total_book",
            "total_closing", "total_result"]
    log = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=cols)
    log = log.reindex(columns=cols)
    for col in ("result", "move_pick", "total_pick", "total_result", "best_total_book"):
        log[col] = log[col].astype(object)
    second = torvik(args.offline)

    nxt = upcoming(now)
    if len(nxt):  # the log needs a spread; games with only a total wait for one
        nxt = nxt[nxt.line.notna()]
    new, added = [], []
    known = {team_key(g[k]) for g in bt.load(SEASON, "games") for k in ("homeTeam", "awayTeam")}
    prices = best_prices(now, known)
    logged = dict(zip(log.game_id, log.index))
    need = [i for i in nxt.id if i not in logged or pd.isna(log.total_line[logged[i]])] if len(nxt) else []
    if need:
        # every upcoming game is rated together, since the day's slate is an input
        ahead = nxt.merge(lm.predict(nxt, now, SEASON), on="id")
        for r in ahead[ahead.id.isin(need)].itertuples():
            tip = pd.Timestamp(r.tipoff)
            game = (tip.tz_convert("America/New_York").date(), team_key(r.home_name), team_key(r.away_name))
            totals = total_fields(r, game, prices)
            if r.id in logged:  # logged before totals existed: add them once
                for col, value in totals.items():
                    log.loc[logged[r.id], col] = value
                added.append({**totals, "tipoff": r.tipoff, "away": r.away_name, "home": r.home_name})
                continue
            side = "home" if r.model > r.line else "away"
            points = -r.line if side == "home" else r.line
            gap = abs(r.model - r.line)
            suspect = bool(r.conflict) or gap >= mv.MAX_GAP
            move = r.predicted_move
            move_side = "home" if move > 0 else "away"
            move_text = (f"{r.home_name} {-r.line:+g}" if move > 0 else f"{r.away_name} {r.line:+g}")
            moving = abs(move) >= MOVE and not suspect
            row = dict(
                logged_at=now.isoformat(timespec="seconds"), game_id=r.id, tipoff=r.tipoff,
                away=r.away_name, home=r.home_name, model_margin=round(r.model, 2),
                line=r.line, open_line=r.open, gap=round(gap, 2), pick_side=side,
                pick=f"{r.home_name if side == 'home' else r.away_name} {points:+g}",
                qualifies=gap >= THRESHOLD and not suspect,
                predicted_close=round(r.line + move, 2), predicted_move=round(move, 2),
                move_pick=move_text if moving else "", check_line=suspect, **totals)
            found = prices.get((*game, move_side if moving else side))
            if found:  # best book price for the side we would take
                point, price, book, seen = found
                row.update(best_line=point, best_price=price, best_book=book,
                           best_age_hours=round((now - seen).total_seconds() / 3600, 1))
            new.append(row)
    if new:
        log = pd.concat([log, pd.DataFrame(new, columns=cols)], ignore_index=True)
    # record Torvik's projection once, only while the game is still ahead
    matched = waiting = 0
    for i, r in log.iterrows():
        tip = pd.Timestamp(r.tipoff)
        if tip <= now or pd.notna(r.torvik_margin):
            continue
        day = tip.tz_convert("America/New_York").date()
        value = second.get((day, team_key(r.home), team_key(r.away)))
        waiting += 1
        if value is not None:
            log.loc[i, "torvik_margin"] = round(value, 2)
            matched += 1
    if waiting:
        print(f"Torvik projection added to {matched} of {waiting} upcoming games.")
    log = grade(log)
    log.to_csv(LOG, index=False)

    q = [r for r in new if r["qualifies"]]
    print(f"Logged {len(new)} new games, {len(q)} with a {THRESHOLD:g}+ point gap.")
    for r in sorted(q, key=lambda r: r["tipoff"]):
        tip = pd.Timestamp(r["tipoff"]).tz_convert("America/New_York")
        print(f"  {tip:%a %I:%M %p}  {r['away']} at {r['home']}: {r['pick']}  (gap {r['gap']:.1f}){best_text(r)}")
    movers = [r for r in new if r["move_pick"]]
    print(f"{len(movers)} spreads predicted to move {MOVE:g}+ points.")
    for r in sorted(movers, key=lambda r: r["tipoff"]):
        tip = pd.Timestamp(r["tipoff"]).tz_convert("America/New_York")
        print(f"  {tip:%a %I:%M %p}  {r['away']} at {r['home']}: {r['move_pick']}  "
              f"(expected move {abs(r['predicted_move']):.1f}){best_text(r)}")
    overs = sorted((r for r in new + added if r["total_pick"]), key=lambda r: r["tipoff"])
    print(f"{len(overs)} totals predicted to move {TOTAL_MOVE:g}+ points.")
    for r in overs:
        tip = pd.Timestamp(r["tipoff"]).tz_convert("America/New_York")
        best = r.get("best_total_book")
        price = (f"\n      best: {r['best_total_line']:g} ({r['best_total_price']:+d}) at {best}"
                 if isinstance(best, str) else "\n      no saved book price")
        print(f"  {tip:%a %I:%M %p}  {r['away']} at {r['home']}: {r['total_pick']}  "
              f"(expected move {abs(r['predicted_total_move']):.1f}){price}")
    for r in new:
        if r["check_line"]:
            print(f"  CHECK LINE: {r['away']} at {r['home']}, home spread {-r['line']:+g}, "
                  f"model {-r['model_margin']:+.1f}")
    scored = log[log.move_pick.fillna("").ne("") & log.closing_line.notna()]
    if len(scored):
        toward = np.sign(scored.predicted_move.astype(float)) * (
            scored.closing_line.astype(float) - scored.line.astype(float))
        print(f"Move picks so far: {len(scored)}, average CLV {toward.mean():+.2f} pts")
    done = log[log.total_pick.fillna("").ne("") & log.total_result.notna()]
    if len(done):
        way = np.where(done.total_pick.str.startswith("Over"), 1, -1)
        toward = way * (done.total_closing.astype(float) - done.total_line.astype(float))
        w, l = (done.total_result == "win").sum(), (done.total_result == "loss").sum()
        print(f"Total picks so far: {w}-{l}, average CLV {np.nanmean(toward):+.2f} pts")
    graded = log[log.qualifies.astype(str).eq("True") & log.result.notna()]
    w, l = (graded.result == "win").sum(), (graded.result == "loss").sum()
    if w + l:
        print(f"6+ record so far: {w}-{l} ({100*w/(w+l):.1f}%), line moved toward pick "
              f"{graded.moved_toward_pick.astype(float).mean():+.2f} pts on average")


if __name__ == "__main__":
    main()
