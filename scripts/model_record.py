"""Read-only record of the model on spreads and totals: real bets, paper picks, board lists.

    cd ~/ncaab-model && .venv/bin/python scripts/model_record.py

Reads data/ CSVs and the downloaded CBBD files. Writes nothing, makes no API calls.
"""
import importlib, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
bt = importlib.import_module("16_backtest_pit")
fin = bt.season_frame(2027).set_index("id")
try:
    team_key = importlib.import_module("19_daily_picks").team_key
except Exception as e:
    print("(could not import team_key:", e, ")")
    team_key = lambda s: str(s).lower().replace(".", "").replace("'", "").strip()

PAY = 100 / 110

def res(v):
    return "win" if v > 0 else "loss" if v < 0 else "push"

def line(label, results, clv=None, profit=None, days=None):
    r = pd.Series(list(results)).dropna()
    r = r[r.isin(["win", "loss", "push"])]
    w, l, p = (r == "win").sum(), (r == "loss").sum(), (r == "push").sum()
    n = w + l + p
    if not n:
        print(f"  {label}: no graded picks"); return
    units = float(np.nansum(profit)) if profit is not None else w * PAY - l
    out = f"  {label}: {w}-{l}-{p}"
    out += f", win {w / (w + l):.1%}" if w + l else ""
    out += f", {units:+.2f}u, ROI {units / n:+.1%}"
    if clv is not None:
        c = pd.Series(list(clv), dtype=float).dropna()
        if len(c):
            out += f", CLV {c.mean():+.2f} pts (beat {int((c > 0).sum())}, lost {int((c < 0).sum())}, n={len(c)})"
    if days is not None and len(days):
        out += f"  [{min(days)} to {max(days)}]"
    print(out)

def day(t):
    return str(pd.Timestamp(t).tz_convert("America/New_York").date()) if pd.notna(t) else None

# ---------- real bets ----------
print("=== REAL BETS (data/my_bets.csv) ===")
B = Path("data/my_bets.csv")
if B.exists():
    b = pd.read_csv(B)
    rows = []
    for x in b.itertuples():
        g = fin.loc[x.game_id] if x.game_id in fin.index else None
        r, c, pr = (x.result if pd.notna(x.result) else None), x.clv, x.profit
        if r is None and g is not None:
            if x.market == "spread":
                s = 1 if team_key(x.team) == team_key(g.home_name) else -1
                r = res(s * (g.hp - g.ap) + x.line)
                c = x.line - s * (-g.close)
            else:
                way = 1 if x.market == "over" else -1
                r = res(way * (g.hp + g.ap - x.line))
                c = way * (g.total - x.line)
        if r is not None and pd.isna(pr):
            pays = x.price / 100 if x.price > 0 else 100 / -x.price
            pr = x.units * {"win": pays, "loss": -1, "push": 0}[r]
        rows.append(dict(kind="spread" if x.market == "spread" else "total", date=x.date, game=x.game,
                         pick=f"{x.team} {x.line:+g}" if x.market == "spread" else f"{x.market} {x.line:g}",
                         price=x.price, units=x.units, result=r, clv=c, profit=pr))
    d = pd.DataFrame(rows)
    for x in d.itertuples():
        print(f"  {x.date} {x.game}: {x.pick} ({int(x.price):+d}, {x.units:g}u) -> {x.result or 'open'}"
              f"{'' if pd.isna(x.clv) else f', CLV {float(x.clv):+.1f}'}")
    for k in ("spread", "total"):
        s = d[d.kind == k]
        line(f"real {k}s", s.result, s.clv, s.profit.astype(float))
    print("  (units here use the logged units and prices; ROI = profit / bets graded)")
else:
    print("  no data/my_bets.csv")
if Path("data/official_bets_clv.csv").exists():
    print("  official_bets_clv.csv:"); print(pd.read_csv("data/official_bets_clv.csv").to_string())

# ---------- paper picks log ----------
L = Path("data/picks_log.csv")
print("\n=== PAPER (data/picks_log.csv) ===")
if L.exists():
    p = pd.read_csv(L)
    p["day"] = p.tipoff.map(day)
    print(f"  {len(p)} games logged, first logged {p.logged_at.min()}, tipoffs {p.day.min()} to {p.day.max()}")
    q = p.qualifies.astype(str) == "True"
    line("spread, model side on every logged game", p.result, p.moved_toward_pick, days=p.day[p.result.notna()])
    line("spread, 6+ point gap picks", p.result[q], p.moved_toward_pick[q], days=p.day[q & p.result.notna()])
    # spread movement picks
    mv = p[p.move_pick.fillna("").ne("") & p.predicted_move.notna()]
    r_, c_ = [], []
    for x in mv.itertuples():
        if x.game_id not in fin.index:
            continue
        g = fin.loc[x.game_id]; home = x.predicted_move > 0
        taken = -x.line if home else x.line
        r_.append(res((g.hp - g.ap if home else g.ap - g.hp) + taken))
        c_.append(taken - (-g.close if home else g.close))
    line("spread, movement picks", r_, c_)
    # totals
    t = p[p.total_pick.fillna("").str.startswith(("Over", "Under"))].copy()
    way = np.where(t.total_pick.str.startswith("Over"), 1, -1)
    line("total picks", t.total_result, way * (t.total_closing - t.total_line), days=t.day[t.total_result.notna()])
    if "best_total_price" in t:
        g = t[t.total_result.isin(["win", "loss", "push"]) & t.best_total_price.notna()]
        if len(g):
            pr = [(100 / -x if x < 0 else x / 100) if r == "win" else -1 if r == "loss" else 0
                  for x, r in zip(g.best_total_price, g.total_result)]
            line("total picks at logged best retail price", g.total_result, profit=pr)
else:
    print("  no data/picks_log.csv")

# Pinnacle CLV
P = Path("data/picks_clv.csv")
print("\n=== PINNACLE CLOSE CLV, spreads (data/picks_clv.csv) ===")
if P.exists():
    c = pd.read_csv(P)
    c = c[c.clv_pts.notna()] if "clv_pts" in c else c.iloc[0:0]
    for lab, s in (("model side, all with a Pinnacle close", c), ("6+ point gaps", c[c.qualifies.astype(str) == "True"])):
        if len(s):
            print(f"  {lab}: n={len(s)}, CLV {s.clv_pts.mean():+.2f} pts, EV at -110 {s.clv_ev_pct_at_minus110.mean():+.2f}%, "
                  f"beat {int((s.clv_pts > 0).sum())}, lost {int((s.clv_pts < 0).sum())}; record {(s.result=='win').sum()}-{(s.result=='loss').sum()}-{(s.result=='push').sum()}")
else:
    print("  no data/picks_clv.csv")

# signals log (board lists)
S = Path("data/signals_log.csv")
print("\n=== BOARD SIGNALS (data/signals_log.csv) ===")
if S.exists():
    s = pd.read_csv(S).drop_duplicates(["section", "game_id"])
    names = {"c": "main totals test", "t": "totals", "m": "spread movement", "w": "mid-size spreads"}
    for k, nm in names.items():
        part = s[s.section == k]
        r_, c_, d_ = [], [], []
        for x in part.itertuples():
            if x.game_id not in fin.index:
                continue
            g = fin.loc[x.game_id]
            if k in ("c", "t"):
                w = 1 if x.side == "over" else -1
                r_.append(res(w * (g.hp + g.ap - x.taken))); c_.append(w * (g.total - x.taken))
            else:
                home = x.side == "home"
                r_.append(res((g.hp - g.ap if home else g.ap - g.hp) + x.taken))
                c_.append(x.taken - (-g.close if home else g.close))
            d_.append(day(x.tipoff))
        line(f"{nm} ({len(part)} logged)", r_, c_, days=d_)
else:
    print("  no data/signals_log.csv")
print("\nCLV vs close: CBBD median close unless marked Pinnacle. Paper units at -110.")
