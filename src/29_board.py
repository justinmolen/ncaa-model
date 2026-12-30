"""One page with every model's numbers for upcoming games, ranked. No API calls.

    python src/29_board.py              # writes data/board.html and opens it

Uses the latest downloaded lines, so numbers can differ from the picks log,
which keeps the line from the first time each game was seen.
"""
import argparse
import html
import importlib
import sqlite3
import webbrowser
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

picks = importlib.import_module("19_daily_picks")
OUT = Path("data/board.html")
BOOKS_NOTE = "LowVig and Bovada are offshore books."


def part(value, target):
    """How far toward a target, from 0 to 1."""
    return 0.0 if pd.isna(value) else float(np.clip(value / target, 0, 1))


def off_market(now, known):
    """(date, home, away) -> [(side, point, price, book, points better than median)]."""
    if not picks.ODDS_DB.exists():
        return {}
    with sqlite3.connect(picks.ODDS_DB) as conn:
        odds = pd.read_sql("select captured_at, event_id, commence_time, home_team, away_team, "
                           "bookmaker, outcome_name, point, price from odds_snapshots "
                           "where market = 'spreads'", conn)
    if odds.empty:
        return {}
    odds["seen"] = pd.to_datetime(odds.captured_at, utc=True, format="ISO8601")
    odds["tip"] = pd.to_datetime(odds.commence_time, utc=True)
    odds = odds[(odds.seen <= now) & (odds.tip > now)]
    odds = odds[(odds.seen == odds.seen.max()) & (now - odds.seen <= timedelta(hours=12))]
    out = {}
    for _, event in odds.groupby("event_id"):
        first = event.iloc[0]
        key = (first.tip.tz_convert("America/New_York").date(),
               picks.odds_team(first.home_team, known), picks.odds_team(first.away_team, known))
        for name, rows in event.groupby("outcome_name"):
            rows = rows[rows.price >= -120]
            if event[event.outcome_name == name].bookmaker.nunique() < 4 or rows.empty:
                continue
            middle = event[event.outcome_name == name].point.median()
            top = rows.sort_values(["point", "price"]).iloc[-1]
            out.setdefault(key, []).append(("home" if name == first.home_team else "away",
                                            float(top.point), int(top.price), top.bookmaker,
                                            float(top.point - middle)))
    return out


def board(now):
    nxt = picks.upcoming(now)
    if not len(nxt):
        return pd.DataFrame()
    games = nxt.merge(picks.lm.predict(nxt, now, picks.SEASON), on="id")
    known = {picks.team_key(g[k]) for g in picks.bt.load(picks.SEASON, "games")
             for k in ("homeTeam", "awayTeam")}
    prices, shop = picks.best_prices(now, known), off_market(now, known)
    log = pd.read_csv(picks.LOG).set_index("game_id") if picks.LOG.exists() else pd.DataFrame()
    rows = []
    for g in games.itertuples():
        tip = pd.Timestamp(g.tipoff)
        key = (tip.tz_convert("America/New_York").date(),
               picks.team_key(g.home_name), picks.team_key(g.away_name))
        r = dict(when=tip.to_pydatetime().astimezone().strftime("%a %-I:%M %p"), tip=tip,
                 game=f"{g.away_name} at {g.home_name}", home=g.home_name, away=g.away_name,
                 line=g.line, model=g.model, market_rating=g.market_rating, total=g.total,
                 model_total=g.model_total, move=g.predicted_move, tmove=g.predicted_total_move,
                 torvik=log.torvik_margin.get(g.id, np.nan) if len(log) else np.nan,
                 bad_spread=bool(g.conflict) or abs(g.model - g.line) >= picks.mv.MAX_GAP,
                 bad_total=bool(g.conflict) or abs(g.model_total - g.total) >= 15)
        # totals: predicted move, and our total leaning the same way
        if pd.notna(g.predicted_total_move) and not r["bad_total"]:
            way = 1 if g.predicted_total_move > 0 else -1
            lean = way * (g.model_total - g.total)
            moving = abs(g.predicted_total_move) >= picks.TOTAL_MOVE
            r["t_score"] = (part(abs(g.predicted_total_move), picks.TOTAL_MOVE) + part(lean, 2)) / 2
            r["t_pick"] = f"{'Over' if way > 0 else 'Under'} {g.total:g}"
            r["t_status"] = ("PICK, model agrees" if moving and lean >= 2 else
                             "PICK" if moving else "not yet")
            found = prices.get((*key, "over" if way > 0 else "under"))
            r["t_best"] = f"{found[0]:g} ({found[1]:+d}) {found[2]}" if found else ""
            r["t_tie"] = abs(g.predicted_total_move)
        # off-market spread the model also likes
        for side, point, price, book, edge in shop.get(key, []):
            agree = point + (g.model if side == "home" else -g.model)
            score = (part(edge, 1.5) + part(agree, 2)) / 2
            if edge > 0 and not r["bad_spread"] and score > r.get("s_score", 0):
                r.update(s_score=score, s_tie=edge + agree, s_edge=edge, s_agree=agree,
                         s_pick=f"{g.home_name if side == 'home' else g.away_name} {point:+g}",
                         s_best=f"{price:+d} {book}",
                         s_status="PICK, model agrees" if edge >= 1.5 and agree >= 2 else "not yet")
        if pd.notna(g.predicted_move) and not r["bad_spread"]:
            home = g.predicted_move > 0
            r["m_score"] = part(abs(g.predicted_move), picks.MOVE)
            r["m_tie"] = abs(g.predicted_move)
            r["m_pick"] = f"{g.home_name} {-g.line:+g}" if home else f"{g.away_name} {g.line:+g}"
            r["m_status"] = "PICK" if abs(g.predicted_move) >= picks.MOVE else "not yet"
        if 8 <= abs(g.line) <= 20 and not r["bad_spread"]:
            home = g.model > g.line
            r["w_score"] = part(abs(g.model - g.line), 3)
            r["w_tie"] = abs(g.model - g.line)
            r["w_pick"] = f"{g.home_name} {-g.line:+g}" if home else f"{g.away_name} {g.line:+g}"
            r["w_status"] = "MEETS" if abs(g.model - g.line) >= 3 else "not yet"
        rows.append(r)
    return pd.DataFrame(rows)


def table(head, rows):
    cells = lambda tag, r: "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in r)
    body = "".join(f"<tr class='{'hit' if 'PICK' in str(r) or 'MEETS' in str(r) else ''}'>"
                   f"{cells('td', r)}</tr>" for r in rows)
    return f"<div class=scroll><table><tr>{cells('th', head)}</tr>{body}</table></div>"


def ranked(d, prefix, head, extra, top=12):
    if f"{prefix}_score" not in d:
        return "<p>Nothing to show.</p>"
    d = d[d[f"{prefix}_score"].fillna(0) > 0].sort_values(
        [f"{prefix}_score", f"{prefix}_tie", "tip"], ascending=[False, False, True]).head(top)
    rows = [[i, f"{int(r[prefix + '_score'] * 100 + 1e-9)}%", r["when"], r["game"], r[prefix + "_pick"],
             *extra(r), r[prefix + "_status"]] for i, (_, r) in enumerate(d.iterrows(), 1)]
    return table(["#", "Closeness", "Time", "Game", "Side", *head, "Status"], rows)


def fmt(v, sign=False):
    return "-" if pd.isna(v) else f"{v:+.1f}" if sign else f"{v:.1f}"


def page(d, now):
    parts = [f"""<!doctype html><meta charset=utf-8><title>Model board</title>
<meta name=viewport content="width=device-width,initial-scale=1"><style>
body{{font:14px -apple-system,system-ui,sans-serif;margin:24px;color:#1b1b1b;background:#fff}}
h2{{margin:28px 0 4px}} p{{margin:2px 0 8px;color:#555}} .scroll{{overflow-x:auto}}
table{{border-collapse:collapse;white-space:nowrap}} th,td{{border:1px solid #ddd;padding:5px 9px;text-align:left}}
th{{background:#f2f2f2}} tr.hit td{{background:#e5f4e5}}
</style><h1>Model board</h1><p>Built {now.to_pydatetime().astimezone():%a %b %-d, %-I:%M %p}. Times are your Mac's.
Green rows meet the rule. Nothing here is a proven edge. {BOOKS_NOTE}</p>"""]
    if not len(d):
        return parts[0] + "<p>No upcoming games with lines in the downloaded data.</p>"
    parts += ["<h2>1. Totals</h2><p>Best lead so far. 100% = line predicted to move 1.5+ and our total 2+ the same way.</p>",
              ranked(d, "t", ["Predicted move", "Our total", "Best price"],
                     lambda r: [fmt(r.tmove, True), fmt(r.model_total), r.t_best or "-"]),
              "<h2>2. Off-market spreads</h2><p>100% = 1.5+ points better than the market and our model likes it by 2+.</p>",
              ranked(d, "s", ["Better than market", "Model likes by", "Price"],
                     lambda r: [fmt(r.s_edge, True), fmt(r.s_agree, True), r.s_best]),
              "<h2>3. Mid-size spreads (watch only)</h2><p>Line 8 to 20 and our model 3+ points off it.</p>",
              ranked(d, "w", ["Model vs line"], lambda r: [fmt(abs(r.model - r.line))]),
              "<h2>4. Spread movement (about break-even in testing)</h2><p>100% = predicted to move 0.75+.</p>",
              ranked(d, "m", ["Predicted move"], lambda r: [fmt(abs(r.move))])]
    spread = lambda v: "-" if pd.isna(v) else f"{-v:+.1f}"
    rows = [[r.when, r.game, spread(r.line), spread(r.model), spread(r.market_rating), spread(r.torvik),
             spread(r.line + r.move), fmt(r.total), fmt(r.model_total), fmt(r.total + r.tmove),
             "check line" if r.bad_spread or r.bad_total else ""]
            for r in d.sort_values("tip").itertuples()]
    parts += ["<h2>All games, every model</h2><p>Spreads are for the home team (negative = home favored).</p>",
              table(["Time", "Game", "Market spread", "Our model", "Market-based rating", "Torvik",
                     "Predicted closing spread", "Market total", "Our total", "Predicted closing total",
                     "Note"], rows)]
    return "".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--now", help="pretend this is the current time (testing)")
    p.add_argument("--no-open", action="store_true")
    args = p.parse_args()
    now = pd.Timestamp(args.now, tz="UTC") if args.now else pd.Timestamp.now(tz="UTC")
    d = board(now)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(page(d, now))
    print(f"{len(d)} games. Board saved to {OUT.resolve()}")
    if len(d) and "t_score" in d:
        print("\nClosest totals:")
        for r in d.sort_values("t_score", ascending=False).head(5).itertuples():
            print(f"  {r.t_score:4.0%}  {r.when:12s} {r.game}: {r.t_pick}  [{r.t_status}]")
    if not args.no_open:
        webbrowser.open(OUT.resolve().as_uri())


if __name__ == "__main__":
    main()
