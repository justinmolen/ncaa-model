"""How the line moved on your bets and the paper picks, and CLV. No API calls.

    python src/31_line_tracker.py       # prints it; 29_board.py shows the charts

CLV is how many points better your number is than the closing line. Until a game
is final, it compares with the latest saved poll (marked "so far").
"""
import html
import importlib
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

picks = importlib.import_module("19_daily_picks")
mine = importlib.import_module("30_my_bets")
TARGET = {"spread": 0.7, "total": 1.0}  # CLV that roughly breaks even at -110
# each game is saved once per section, the first time the board shows it as a pick
SIGNALS = Path("data/signals_log.csv")
SECTIONS = {"c": "main test", "t": "totals", "m": "spread movement", "w": "mid-size spreads"}
FRESH_HOURS = 2  # only save a pick if the downloaded lines are this recent


def day_of(tip):
    return pd.Timestamp(tip).tz_convert("America/New_York").date()


def history(now, known):
    """(date, home key, away key, 'spread' or 'total') -> the line at each poll before tip.

    Spreads are the expected home margin, so +6 means the home team is favored by 6.
    """
    if not picks.ODDS_DB.exists():
        return {}
    with sqlite3.connect(picks.ODDS_DB) as conn:
        try:
            odds = pd.read_sql(
                "select captured_at, event_id, commence_time, home_team, away_team, market, "
                "outcome_name, point from odds_snapshots where market in ('spreads', 'totals')", conn)
        except pd.errors.DatabaseError:
            return {}
    if odds.empty:
        return {}
    odds["seen"] = pd.to_datetime(odds.captured_at, utc=True, format="ISO8601")
    odds["tip"] = pd.to_datetime(odds.commence_time, utc=True)
    odds = odds[(odds.seen <= now) & (odds.seen < odds.tip)]
    wanted = ((odds.market == "totals") & (odds.outcome_name == "Over")) | (
        (odds.market == "spreads") & (odds.outcome_name == odds.home_team))
    out = {}
    for (_, market), rows in odds[wanted].groupby(["event_id", "market"]):
        first = rows.iloc[0]
        home = picks.odds_team(first.home_team, known)
        away = picks.odds_team(first.away_team, known)
        if not home or not away:
            continue
        line = rows.groupby("seen").point.median().sort_index()
        if market == "spreads":
            line = -line
        out[day_of(first.tip), home, away, "total" if market == "totals" else "spread"] = line
    return out


def lookup(lines, tip, home, away, kind):
    """The polled lines for a game, also when the two feeds swap home and away."""
    day, h, a = day_of(tip), picks.team_key(home), picks.team_key(away)
    if (day, h, a, kind) in lines:
        return lines[day, h, a, kind]
    seen = lines.get((day, a, h, kind))
    return -seen if seen is not None and kind == "spread" else seen


def openers():
    """game id -> (opening expected home margin, opening total), median across books."""
    out = {}
    for r in picks.bt.load(picks.SEASON, "lines"):
        quotes = [x for x in r.get("lines") or [] if not picks.bt.bad_quote(x)]
        spread = picks.bt.median(x.get("spreadOpen") for x in quotes)
        out[r["gameId"]] = (-spread, picks.bt.median(x.get("overUnderOpen") for x in quotes))
    return out


def first_pull_match(lines):
    """How close our first poll of each game was to the opening line."""
    opened = openers()
    gaps = {"spread": [], "total": []}
    for g in mine.games_by_id().values():
        if g["id"] not in opened:
            continue
        for kind, opening in zip(("spread", "total"), opened[g["id"]]):
            seen = lookup(lines, g["startDate"], g["homeTeam"], g["awayTeam"], kind)
            if seen is not None and not pd.isna(opening):
                gaps[kind].append(abs(seen.iloc[0] - opening))
    out = []
    for kind, gap in gaps.items():
        gap = np.array(gap)
        if len(gap):
            out.append(f"{kind}s: matched the opener in {(gap == 0).mean():.0%} of {len(gap)} games, "
                       f"within half a point in {(gap <= 0.5).mean():.0%}, average gap {gap.mean():.1f} pts")
    return out


def follow(seen, sign, taken, closing):
    """CLV and the path of the number for one side.

    seen: the polled numbers as this side would take them. sign: +1 when a higher
    number later is good for us, -1 when a lower one is.
    """
    path = [] if seen is None else list(seen)
    changes = [v for i, v in enumerate(path) if not i or v != path[i - 1]]
    final = not pd.isna(closing)
    last = closing if final else (path[-1] if path else np.nan)
    if final and (not changes or changes[-1] != closing):
        changes.append(closing)
    clv = sign * (last - taken) if not pd.isna(last) else np.nan
    return dict(path=changes, taken=taken, last=last, clv=clv, final=final)


def my_rows(lines):
    bets = mine.read()
    if not len(bets):
        return []
    bets = mine.grade(bets)
    games, opened, out = mine.games_by_id(), openers(), []
    for b in bets.itertuples():
        g = games.get(b.game_id)
        if not g:
            continue
        kind = "spread" if b.market == "spread" else "total"
        seen = lookup(lines, g["startDate"], g["homeTeam"], g["awayTeam"], kind)
        opening = opened.get(b.game_id, (np.nan, np.nan))[kind == "total"]
        closing = float(b.closing) if pd.notna(b.closing) else np.nan
        if kind == "spread":  # the handicap of the team you took; lower later is good
            home = picks.team_key(b.team) == picks.team_key(g["homeTeam"])
            sign = -1
            opening = -opening if home else opening
            if seen is not None:
                seen = -seen if home else seen
            pick = f"{b.team} {b.line:+g}"
        else:
            sign = 1 if b.market == "over" else -1
            pick = f"{b.market.title()} {b.line:g}"
        out.append(dict(kind=kind, date=str(b.date), game=b.game, pick=pick, opening=opening,
                        result=b.result if pd.notna(b.result) else "open",
                        **follow(seen, sign, float(b.line), closing)))
    return out


def paper_rows(lines, group):
    """Logged picks: group is 'total' or 'spread' (the spread movement picks)."""
    if not picks.LOG.exists():
        return []
    log = pd.read_csv(picks.LOG)
    col = "total_pick" if group == "total" else "move_pick"
    if col not in log:
        return []
    finals = picks.bt.season_frame(picks.SEASON).set_index("id")
    opened, out = openers(), []
    for r in log[log[col].fillna("").ne("")].itertuples():
        seen = lookup(lines, r.tipoff, r.home, r.away, group)
        opening = opened.get(r.game_id, (np.nan, np.nan))[group == "total"]
        done = r.game_id in finals.index
        if group == "total":
            over = r.total_pick.startswith("Over")
            sign, taken = (1 if over else -1), r.total_line
            closing = r.total_closing if done else np.nan
            pick = r.total_pick
            result = r.total_result if pd.notna(r.total_result) else "open"
        else:  # r.line is the expected home margin
            if pd.isna(r.predicted_move):
                continue
            home = r.predicted_move > 0
            sign, taken = -1, -r.line if home else r.line
            opening = -opening if home else opening
            closing = np.nan
            if done:
                close = finals.close.loc[r.game_id]
                closing = -close if home else close
            if seen is not None:
                seen = -seen if home else seen
            pick = f"{r.home if home else r.away} {taken:+g}"
            result = "open"
            if done:
                margin = finals.hp.loc[r.game_id] - finals.ap.loc[r.game_id]
                value = (margin if home else -margin) + taken
                result = "win" if value > 0 else "loss" if value < 0 else "push"
        out.append(dict(kind=group, date=str(day_of(r.tipoff)), game=f"{r.away} at {r.home}",
                        pick=pick, result=result, opening=opening, **follow(seen, sign, float(taken), closing)))
    return out


def lines_age_hours(now):
    files = list(Path(f"data/raw/cbbd/{picks.SEASON}").glob("lines_*.json.gz"))
    if not files:
        return np.inf
    return (now.timestamp() - max(f.stat().st_mtime for f in files)) / 3600


def record_signals(d, now):
    """Save picks the first time they appear, including ones that show up after the first log."""
    if not len(d):
        return 0
    # the main test checks its own prices, so only the other lists need a fresh download
    keys = list(SECTIONS) if lines_age_hours(now) <= FRESH_HOURS else ["c"]
    old = pd.read_csv(SIGNALS) if SIGNALS.exists() else pd.DataFrame(
        columns=["seen_at", "section", "game_id", "tipoff", "away", "home", "side", "taken"])
    saved = set(zip(old.section, old.game_id))
    opened, new = openers(), []
    for r in d.to_dict("records"):
        for key in keys:
            status = r.get(f"{key}_status")
            if not isinstance(status, str) or not status.startswith(("PICK", "MEETS")):
                continue
            if (key, r["game_id"]) in saved:
                continue
            if key == "c":  # the number at a retail book, not the market median
                side = "over" if r["tmove"] > 0 else "under"
                taken = r["c_line"]
            elif key == "t":
                side = "over" if r["tmove"] > 0 else "under"
                taken = r["total"]
            else:
                home = r["move"] > 0 if key == "m" else r["model"] > r["line"]
                side = "home" if home else "away"
                taken = -r["line"] if home else r["line"]
            new.append(dict(seen_at=now.isoformat(), section=key, game_id=r["game_id"],
                            tipoff=r["tip"].isoformat(), away=r["away"], home=r["home"],
                            side=side, taken=taken, market=r["total"] if key in ("c", "t") else taken,
                            predicted=r["move"] if key == "m" else r.get("tmove")))
    if new:
        SIGNALS.parent.mkdir(exist_ok=True)
        fresh = pd.DataFrame(new)
        (pd.concat([old, fresh]) if len(old) else fresh).to_csv(SIGNALS, index=False)
    return len(new)


def signal_rows(lines, key):
    if not SIGNALS.exists():
        return []
    log = pd.read_csv(SIGNALS)
    finals = picks.bt.season_frame(picks.SEASON).set_index("id")
    opened, out = openers(), []
    kind = "total" if key in ("c", "t") else "spread"
    for r in log[log.section == key].itertuples():
        seen = lookup(lines, r.tipoff, r.home, r.away, kind)
        opening = opened.get(r.game_id, (np.nan, np.nan))[kind == "total"]
        done = r.game_id in finals.index
        closing, result = np.nan, "open"
        if kind == "total":
            sign = 1 if r.side == "over" else -1
            pick = f"{r.side.title()} {r.taken:g}"
            if done:
                closing = finals.total.loc[r.game_id]
                value = sign * (finals.hp.loc[r.game_id] + finals.ap.loc[r.game_id] - r.taken)
        else:
            home, sign = r.side == "home", -1
            opening = -opening if home else opening
            if seen is not None:
                seen = -seen if home else seen
            pick = f"{r.home if home else r.away} {r.taken:+g}"
            if done:
                close = finals.close.loc[r.game_id]
                closing = -close if home else close
                margin = finals.hp.loc[r.game_id] - finals.ap.loc[r.game_id]
                value = (margin if home else -margin) + r.taken
        if done:
            result = "win" if value > 0 else "loss" if value < 0 else "push"
        out.append(dict(kind=kind, date=str(day_of(r.tipoff)), game=f"{r.away} at {r.home}", pick=pick,
                        result=result, opening=opening,
                        # movement of the market's own number: no credit for shopping between books
                        moved=sign * (closing - getattr(r, "market", np.nan)),
                        **follow(seen, sign, float(r.taken), closing)))
    return out


def summary(rows, word="picks"):
    clv = np.array([r["clv"] for r in rows if not pd.isna(r["clv"])], dtype=float)
    w = sum(r["result"] == "win" for r in rows)
    l = sum(r["result"] == "loss" for r in rows)
    if not len(clv):
        return f"{len(rows)} {word}, record {w}-{l}, no later line to compare yet."
    return (f"{len(rows)} {word}, record {w}-{l}. Line moved our way on {(clv > 0).sum()}, against on "
            f"{(clv < 0).sum()}, unchanged on {(clv == 0).sum()}. Average CLV {clv.mean():+.2f} pts.")


def spark(r, width=150, height=34):
    """The number over time; the dashed line is where we took it."""
    path = r["path"]
    if len(path) < 2:
        return "-"
    low, high = min(*path, r["taken"]), max(*path, r["taken"])
    y = lambda v: height / 2 if high == low else height - 5 - (v - low) / (high - low) * (height - 10)
    x = lambda i: 4 + i * (width - 8) / (len(path) - 1)
    points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(path))
    return (f"<svg width={width} height={height} role=img aria-label='line history'>"
            f"<line x1=0 x2={width} y1={y(r['taken']):.1f} y2={y(r['taken']):.1f} stroke='#999' "
            f"stroke-dasharray='4 3'/><polyline points='{points}' fill=none stroke='#1f5fbf' "
            f"stroke-width=2 /><circle cx={x(len(path) - 1):.1f} cy={y(path[-1]):.1f} r=3 fill='#1f5fbf'/></svg>")


def numbers(r):
    fmt = (lambda v: f"{v:+g}") if r["kind"] == "spread" else (lambda v: f"{v:g}")
    path = " → ".join(fmt(v) for v in r["path"][-6:]) or "-"
    last = "-" if pd.isna(r["last"]) else fmt(r["last"])
    clv = "-" if pd.isna(r["clv"]) else f"{round(r['clv'], 1) + 0.0:+.1f}" + ("" if r["final"] else " so far")
    opening = "-" if pd.isna(r["opening"]) else fmt(r["opening"])
    return opening, path, last, clv


def table(rows):
    head = ["Date", "Game", "Our side", "Opened", "Line history", "Chart", "Closing / latest", "CLV", "Result"]
    body = ""
    for r in sorted(rows, key=lambda r: r["date"], reverse=True):
        opening, path, last, clv = numbers(r)
        color = "" if pd.isna(r["clv"]) or r["clv"] == 0 else "#e5f4e5" if r["clv"] > 0 else "#fbe5e5"
        cells = [html.escape(str(v)) for v in (r["date"], r["game"], r["pick"], opening, path)]
        body += ("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + f"<td>{spark(r)}</td>"
                 f"<td>{last}</td><td style='background:{color}'>{clv}</td><td>{r['result']}</td></tr>")
    return ("<div class=scroll><table><tr>" + "".join(f"<th>{h}</th>" for h in head)
            + f"</tr>{body}</table></div>")


def sections(now):
    """(title, rows, CLV needed to break even) for bets and each paper group."""
    known = {picks.team_key(g[k]) for g in picks.bt.load(picks.SEASON, "games")
             for k in ("homeTeam", "awayTeam")}
    lines = history(now, known)
    return lines, [("My bets", my_rows(lines), "about 1 pt on totals, 0.7 on spreads"),
            ("Paper picks: totals", paper_rows(lines, "total"), f"about {TARGET['total']:g} pt"),
            ("Paper picks: spread movement", paper_rows(lines, "spread"), f"about {TARGET['spread']:g} pts")]


def section_html(now):
    lines, groups = sections(now)
    out = ("<h2>Line movement and CLV</h2><p class=text>CLV is how many points better our number is "
           "than the closing line. Green: the line moved our way. Red: against. The dashed line on each "
           "chart is the number we took. Charts use this Mac's saved polls, so gaps between polls are "
           "not shown.</p>")
    match = first_pull_match(lines)
    if match:
        out += ("<p class=text><b>Our first pull against the opening line:</b><br>"
                + "<br>".join(match) + "</p>")
    for title, rows, needed in groups:
        if not rows:
            continue
        shown = sorted(rows, key=lambda r: r["date"], reverse=True)
        part = table(shown[:25])
        if len(shown) > 25:
            part += f"<p>Showing the newest 25 of {len(shown)}; the summary counts all of them.</p>"
        out += (f"<h3>{title}</h3><p>{html.escape(summary(rows, "bets" if title == "My bets" else "picks"))} Break-even needs {needed}.</p>{part}")
    late = signal_summaries(lines)
    if late:
        out += ("<h3>Picks as they first appeared</h3><p class=text>Every pick the board has shown, at "
                "the number on screen the first time, including ones that appeared after the line had "
                "already moved. The tests only covered opening lines, so this is how we find out whether "
                "later picks are any good.</p>")
        for title, rows in late:
            out += f"<p><b>{html.escape(title)}</b></p>" + table(
                sorted(rows, key=lambda r: r["date"], reverse=True)[:15])
    return out


def signal_summaries(lines):
    out = []
    for key, name in SECTIONS.items():
        rows = signal_rows(lines, key)
        if rows:
            out.append((f"{name.capitalize()}: {summary(rows)}", rows))
    return out


def main():
    lines, groups = sections(pd.Timestamp.now(tz="UTC"))
    print("First pull against the opening line:", *first_pull_match(lines), sep="\n  ")
    for title, rows, needed in groups:
        print(f"\n{title}: {summary(rows, "bets" if title == "My bets" else "picks")}")
        for r in sorted(rows, key=lambda r: r["date"], reverse=True)[:12]:
            opening, path, _, clv = numbers(r)
            print(f"  {r['date']}  {r['game']}: {r['pick']}  opened {opening}  [{path}]  CLV {clv}  {r['result']}")


if __name__ == "__main__":
    main()
