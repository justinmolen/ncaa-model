"""Log paper picks for upcoming games and grade finished ones.

    python src/19_daily_picks.py          # about 9 API calls per run

Needs the data from 15_pull_cbbd.py and 17_pull_rosters.py.
Each game is logged once, the first time it has a line, and never revised.
The rule under test: model and line differ by 6+ points. Paper only.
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
pre = importlib.import_module("18_backtest_preseason")
mv = importlib.import_module("21_backtest_line_movement")
SEASON, THRESHOLD, PENALTY = 2027, 6.0, 8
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
    """Best saved spread per team, from each book's latest poll before now."""
    if not ODDS_DB.exists():
        return {}
    with sqlite3.connect(ODDS_DB) as conn:
        try:
            odds = pd.read_sql(
                "select captured_at, event_id, commence_time, home_team, away_team, bookmaker, "
                "outcome_name, point, price from odds_snapshots where market = 'spreads'", conn)
        except pd.errors.DatabaseError:
            return {}
    if odds.empty:
        return {}
    odds["seen"] = pd.to_datetime(odds.captured_at, utc=True, format="ISO8601")
    odds["tip"] = pd.to_datetime(odds.commence_time, utc=True)
    odds = odds[(odds.seen <= now) & (odds.tip > now) & (now - odds.seen <= timedelta(hours=24))]
    odds = odds.sort_values("seen").groupby(["event_id", "bookmaker", "outcome_name"]).tail(1)
    out = {}
    for _, event in odds.groupby("event_id"):
        first = event.iloc[0]
        home, away = odds_team(first.home_team, known), odds_team(first.away_team, known)
        if not home or not away:
            continue
        day = first.tip.tz_convert("America/New_York").date()
        for name, rows in event.groupby("outcome_name"):
            side = "home" if name == first.home_team else "away"
            top = rows.sort_values(["point", "price"]).iloc[-1]  # most points, then best price
            out[day, home, away, side] = (float(top.point), int(top.price), top.bookmaker, top.seen)
    return out


def refresh(now, quick=False):
    """Re-download the last 10 and next 2 days into files that override older ones."""
    load_dotenv()
    key = os.environ["CBBD_API_KEY"]
    first, last = now.date() - timedelta(days=10), now.date() + timedelta(days=2)
    tag = "recent"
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
        dest.write_bytes(gzip.compress(json.dumps(rows).encode()))
    if not quick:  # the full download replaces anything the light checks saved
        for old in (bt.RAW / str(SEASON)).glob("*_2999_soon.json.gz"):
            old.unlink()


def upcoming(now):
    games = {g["id"]: g for g in bt.load(SEASON, "games")}
    lines = {r["gameId"]: r.get("lines") or [] for r in bt.load(SEASON, "lines")}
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
        if np.isnan(spread):
            continue
        rows.append(dict(
            season=SEASON, id=g["id"], day=start.tz_convert("America/New_York").date(),
            tipoff=start.isoformat(), home=g["homeTeamId"], away=g["awayTeamId"],
            home_name=g["homeTeam"], away_name=g["awayTeam"],
            site=0 if g["neutralSite"] else 1, hp=np.nan, ap=np.nan, poss=np.nan, pace=np.nan,
            line=-spread, open=-bt.median(x.get("spreadOpen") for x in ls),
            conflict=len(ls) < len(quotes)))
    return pd.DataFrame(rows)


def predict(now, nxt):
    """Ratings from games that started before now, then predictions for nxt."""
    frames = {s: bt.season_frame(s) for s in (2024, 2025, 2026, SEASON)}
    _, end24 = bt.run_season(frames[2024], None, 4, pre.HALF_LIFE, pre.CARRY)
    _, end25 = bt.run_season(frames[2025], end24, 4, pre.HALF_LIFE, pre.CARRY)
    feats = {s: pre.features(s) for s in (2025, 2026, SEASON)}
    coefs = pre.fit(end24, end25, feats[2025])
    end, past = end24, {}
    for s in (2025, 2026):
        past[s], end = bt.run_season(frames[s], pre.roster_prior(end, feats[s], coefs),
                                     PENALTY, pre.HALF_LIFE, 1.0)
    cur = frames[SEASON]
    started = {g["id"] for g in bt.load(SEASON, "games") if pd.Timestamp(g["startDate"]) < now}
    cur = cur[cur.id.isin(started)]
    teams = set(cur.home) | set(cur.away) | set(end[0])
    nxt = nxt[nxt.home.isin(teams) & nxt.away.isin(teams)]
    both = pd.concat([cur, nxt]).sort_values(["day", "id"])
    preds, _ = bt.run_season(both, pre.roster_prior(end, feats[SEASON], coefs),
                             PENALTY, pre.HALF_LIFE, 1.0)
    return add_movement(nxt.merge(preds, on="id"), frames, past[2026], cur)


def with_lines(frame, season):
    lines = mv.same_book_lines(season)
    d = frame[frame.id.isin(lines)].copy()
    d["opening"] = [lines[i][0] for i in d.id]
    d["closing"] = [lines[i][1] for i in d.id]
    return d


def add_movement(nxt, frames, preds26, cur):
    """Predicted closing line, fitted on 2025-26 as in 21_backtest_line_movement."""
    train = with_lines(frames[2026].merge(preds26, on="id"), 2026)
    train = mv.add_history(train[(train.model - train.opening).abs() < mv.MAX_GAP].copy())
    weights = np.linalg.lstsq(mv.design(train, "full"),
                              (train.closing - train.opening).to_numpy(), rcond=None)[0]
    # team history from this season's finished games, then the upcoming ones
    done = with_lines(cur, SEASON)
    ahead = nxt.assign(opening=nxt.line, closing=nxt.line, hp=0, ap=0)
    hist = mv.add_history(pd.concat([done, ahead]).sort_values(["day", "id"]))
    hist = hist.set_index("id").loc[nxt.id].reset_index()
    nxt = nxt.reset_index(drop=True)
    nxt["predicted_move"] = mv.design(hist.assign(model=nxt.model, opening=nxt.line), "full") @ weights
    return nxt


def grade(log):
    done = bt.season_frame(SEASON).set_index("id")
    for i, r in log.iterrows():
        if r.game_id not in done.index or pd.notna(r.result):
            continue
        g = done.loc[r.game_id]
        side = 1 if r.pick_side == "home" else -1
        margin = side * ((g.hp - g.ap) - r.line)
        log.loc[i, "result"] = "win" if margin > 0 else "loss" if margin < 0 else "push"
        log.loc[i, "closing_line"] = g.close
        log.loc[i, "moved_toward_pick"] = side * (g.close - r.line)
    return log


def best_text(r):
    if "best_book" not in r:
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
            "best_line", "best_price", "best_book", "best_age_hours"]
    log = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=cols)
    log = log.reindex(columns=cols)
    log["result"] = log["result"].astype(object)
    second = torvik(args.offline)

    nxt = upcoming(now)
    new = []
    if len(nxt):
        nxt = nxt[~nxt.id.isin(set(log.game_id))]
    if len(nxt):
        for r in predict(now, nxt).itertuples():
            side = "home" if r.model > r.line else "away"
            points = -r.line if side == "home" else r.line
            gap = abs(r.model - r.line)
            suspect = bool(r.conflict) or gap >= mv.MAX_GAP
            move = r.predicted_move
            move_side = (r.home_name, -r.line) if move > 0 else (r.away_name, r.line)
            new.append(dict(
                logged_at=now.isoformat(timespec="seconds"), game_id=r.id, tipoff=r.tipoff,
                away=r.away_name, home=r.home_name, model_margin=round(r.model, 2),
                line=r.line, open_line=r.open, gap=round(abs(r.model - r.line), 2), pick_side=side,
                pick=f"{r.home_name if side == 'home' else r.away_name} {points:+g}",
                qualifies=gap >= THRESHOLD and not suspect,
                predicted_close=round(r.line + move, 2), predicted_move=round(move, 2),
                move_pick=f"{move_side[0]} {move_side[1]:+g}" if abs(move) >= 1 and not suspect else "",
                check_line=suspect))
    known = {team_key(g[k]) for g in bt.load(SEASON, "games") for k in ("homeTeam", "awayTeam")}
    prices = best_prices(now, known)
    for r in new:  # best book price for the side we would take
        day = pd.Timestamp(r["tipoff"]).tz_convert("America/New_York").date()
        side = r["pick_side"]
        if r["move_pick"]:
            side = "home" if r["predicted_move"] > 0 else "away"
        found = prices.get((day, team_key(r["home"]), team_key(r["away"]), side))
        if found:
            point, price, book, seen = found
            r.update(best_line=point, best_price=price, best_book=book,
                     best_age_hours=round((now - seen).total_seconds() / 3600, 1))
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
    print(f"{len(movers)} with a predicted line move of 1+ points.")
    for r in sorted(movers, key=lambda r: r["tipoff"]):
        tip = pd.Timestamp(r["tipoff"]).tz_convert("America/New_York")
        print(f"  {tip:%a %I:%M %p}  {r['away']} at {r['home']}: {r['move_pick']}  "
              f"(expected move {abs(r['predicted_move']):.1f}){best_text(r)}")
    for r in new:
        if r["check_line"]:
            print(f"  CHECK LINE: {r['away']} at {r['home']}, home spread {-r['line']:+g}, "
                  f"model {-r['model_margin']:+.1f}")
    scored = log[log.move_pick.fillna("").ne("") & log.closing_line.notna()]
    if len(scored):
        toward = np.sign(scored.predicted_move.astype(float)) * (
            scored.closing_line.astype(float) - scored.line.astype(float))
        print(f"Move picks so far: {len(scored)}, average CLV {toward.mean():+.2f} pts")
    graded = log[log.qualifies.astype(str).eq("True") & log.result.notna()]
    w, l = (graded.result == "win").sum(), (graded.result == "loss").sum()
    if w + l:
        print(f"6+ record so far: {w}-{l} ({100*w/(w+l):.1f}%), line moved toward pick "
              f"{graded.moved_toward_pick.astype(float).mean():+.2f} pts on average")


if __name__ == "__main__":
    main()
