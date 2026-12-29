"""Point-in-time ratings backtest against market lines (CBBD data).

    python src/16_backtest_pit.py

Each day's ratings use only games from earlier dates. Settings are chosen on the
2025 season (2024 supplies the starting ratings); 2026 and 2027 are held out.
"""
import glob
import gzip
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/cbbd")
OUT = Path("data/pit_predictions.csv")


def load(season, name):
    rows = []
    for f in sorted(glob.glob(str(RAW / str(season) / f"{name}_2*.json.gz"))):
        rows += json.loads(gzip.decompress(Path(f).read_bytes()))
    return rows


def median(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else np.nan


def bad_quote(x):
    """True when the spread and moneyline name different favorites."""
    h, a, sp = x.get("homeMoneyline"), x.get("awayMoneyline"), x.get("spread")
    return bool(h and a and sp is not None and abs(sp) >= 4 and (h < a) != (sp < 0))


def season_frame(season):
    box = {}
    for r in load(season, "games_teams"):
        ts = r.get("teamStats") or {}
        poss, mins = ts.get("possessions"), r.get("gameMinutes") or 40
        if poss and 45 <= poss * 40 / mins <= 100:
            box[r["gameId"]] = (poss, poss * 40 / mins)
    lines = {}
    for r in load(season, "lines"):
        ls = [x for x in r.get("lines") or [] if not bad_quote(x)]
        lines[r["gameId"]] = [median(x.get(k) for x in ls) for k in
                              ("spread", "spreadOpen", "overUnder", "overUnderOpen")]
    rows = {}
    for g in load(season, "games"):
        if (g["status"] != "final" or g["id"] not in box or not g["homeConference"]
                or not g["awayConference"] or not g["homePoints"]):
            continue
        poss, pace = box[g["id"]]
        sp, spo, ou, ouo = lines.get(g["id"], [np.nan] * 4)
        day = pd.Timestamp(g["startDate"]).tz_convert("America/New_York").date()
        rows[g["id"]] = dict(
            season=season, id=g["id"], day=day, home=g["homeTeamId"], away=g["awayTeamId"],
            home_name=g["homeTeam"], away_name=g["awayTeam"],
            site=0 if g["neutralSite"] else 1, hp=g["homePoints"], ap=g["awayPoints"],
            poss=poss, pace=pace, close=-sp, open=-spo, total=ou, total_open=ouo)
    return pd.DataFrame(rows.values()).sort_values(["day", "id"])


def run_season(df, prior, lam, half_life, carry, lag=0):
    """Walk one season day by day. Returns predictions and end-of-season ratings."""
    teams = sorted(set(df.home) | set(df.away))
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    # efficiency: [offense x n, defense x n, mean, home edge]; pace: [team x n, mean]
    m, k = 2 * n + 2, n + 1
    b0, p0 = np.zeros(m), np.zeros(k)
    b0[-2:], p0[-1] = (105.0, 1.6), 68.0
    if prior:
        eff, pace, (mean, hfa, pmean) = prior
        for t, i in ix.items():
            if t in eff:
                b0[i], b0[n + i] = carry * eff[t][0], carry * eff[t][1]
                p0[i] = carry * pace[t]
        b0[-2:], p0[-1] = (mean, hfa), pmean
    pen = np.r_[np.full(2 * n, lam), 2.0, 50.0]
    ppen = np.r_[np.full(n, lam), 2.0]
    A, a = np.zeros((m, m)), np.zeros(m)
    B, c = np.zeros((k, k)), np.zeros(k)
    preds, last, pending = [], None, []
    for day, games in df.groupby("day"):
        if last is not None:
            d = 0.5 ** ((day - last).days / half_life)
            A, a, B, c = A * d, a * d, B * d, c * d
        last = day
        # results from before today minus `lag` days become visible
        ready = [g for g in pending if (day - g.day).days > lag]
        pending = [g for g in pending if (day - g.day).days <= lag]
        for g in ready:
            if pd.isna(g.hp):  # not played yet
                continue
            h, v = ix[g.home], ix[g.away]
            for off, dfn, sign, pts in ((h, v, g.site, g.hp), (v, h, -g.site, g.ap)):
                cols = np.array([off, n + dfn, 2 * n, 2 * n + 1])
                x = np.array([1.0, 1.0, 1.0, sign])
                w = g.poss / 68
                A[np.ix_(cols, cols)] += w * np.outer(x, x)
                a[cols] += w * x * (100 * pts / g.poss)
            cols = np.array([h, v, n])
            B[np.ix_(cols, cols)] += 1
            c[cols] += g.pace
        beta = np.linalg.solve(A + np.diag(pen), a + pen * b0)
        tempo = np.linalg.solve(B + np.diag(ppen), c + ppen * p0)
        for g in games.itertuples():
            h, v = ix[g.home], ix[g.away]
            eh = beta[-2] + beta[h] + beta[n + v] + beta[-1] * g.site
            ea = beta[-2] + beta[v] + beta[n + h] - beta[-1] * g.site
            poss = tempo[-1] + tempo[h] + tempo[v]
            preds.append((g.id, (eh - ea) * poss / 100, (eh + ea) * poss / 100))
        pending += list(games.itertuples())
    for g in pending:  # season over: add whatever is left for the end ratings
        if pd.isna(g.hp):
            continue
        h, v = ix[g.home], ix[g.away]
        for off, dfn, sign, pts in ((h, v, g.site, g.hp), (v, h, -g.site, g.ap)):
            cols = np.array([off, n + dfn, 2 * n, 2 * n + 1])
            x = np.array([1.0, 1.0, 1.0, sign])
            w = g.poss / 68
            A[np.ix_(cols, cols)] += w * np.outer(x, x)
            a[cols] += w * x * (100 * pts / g.poss)
        cols = np.array([h, v, n])
        B[np.ix_(cols, cols)] += 1
        c[cols] += g.pace
    beta = np.linalg.solve(A + np.diag(pen), a + pen * b0)
    tempo = np.linalg.solve(B + np.diag(ppen), c + ppen * p0)
    end = ({t: (beta[i], beta[n + i]) for t, i in ix.items()},
           {t: tempo[i] for t, i in ix.items()}, (beta[-2], beta[-1], tempo[-1]))
    return pd.DataFrame(preds, columns=["id", "model", "model_total"]), end


def run(frames, params, seasons):
    prior, out = None, []
    for s in seasons:
        preds, prior = run_season(frames[s], prior, *params)
        out.append(frames[s].merge(preds, on="id"))
    return pd.concat(out)


def report(df, label):
    df = df.assign(actual=df.hp - df.ap, points=df.hp + df.ap)
    print(f"\n=== {label} ===")
    for name, line, act, mod in (("SPREAD", "close", "actual", "model"),
                                 ("TOTAL", "total", "points", "model_total")):
        opening = "open" if name == "SPREAD" else "total_open"
        d = df.dropna(subset=[line])
        x, y = (d[mod] - d[line]).to_numpy(), (d[act] - d[line]).to_numpy()
        x, y = x - x.mean(), y - y.mean()
        slope = (x @ y) / (x @ x)
        se = math.sqrt(((y - slope * x) ** 2).sum() / (len(x) - 2) / (x @ x))
        print(f"{name} n={len(d)}  avg miss: model {(d[act]-d[mod]).abs().mean():.3f}  "
              f"line {(d[act]-d[line]).abs().mean():.3f}  | weight model adds to line: "
              f"{slope:+.3f} +/- {1.96*se:.3f}")
        for col, tag in ((line, "vs line"), (opening, "vs open")):
            o = d.dropna(subset=[col])
            if name == "SPREAD":  # 10+ point gaps are often bad lines
                o = o[(o[mod] - o[col]).abs() < 10]
            if len(o) < 200:
                continue
            for t in (0, 3, 6):
                gap = o[mod] - o[col]
                pick = o[(gap.abs() >= t) & (gap != 0)]
                side = np.sign(pick[mod] - pick[col])
                res = side * (pick[act] - pick[col])
                wins, losses = int((res > 0).sum()), int((res < 0).sum())
                if wins + losses == 0:
                    continue
                clv = f"  line moved toward pick {(side*(pick[line]-pick[col])).mean():+.2f} pts" \
                    if col != line else ""
                print(f"   {tag} gap>={t}: {wins}-{losses} = {100*wins/(wins+losses):.1f}%{clv}")


def main():
    frames = {s: season_frame(s) for s in (2024, 2025, 2026, 2027)}
    print("games used:", {s: len(f) for s, f in frames.items()})
    best = None
    for params in itertools.product((4, 8, 16), (30, 60, 120, 1e9), (0.5, 0.7, 0.9)):
        d = run(frames, params, (2024, 2025))
        d = d[d.season == 2025]
        err = (d.hp - d.ap - d.model).abs().mean()
        if best is None or err < best[0]:
            best = (err, params)
    print(f"chosen on 2025: penalty={best[1][0]} half_life_days={best[1][1]:g} "
          f"carryover={best[1][2]} (avg miss {best[0]:.3f})")
    all_preds = run(frames, best[1], (2024, 2025, 2026, 2027))
    all_preds.to_csv(OUT, index=False)
    report(all_preds[all_preds.season == 2025], "2024-25 (used for tuning)")
    report(all_preds[all_preds.season == 2026], "2025-26 (held out)")
    report(all_preds[all_preds.season == 2027], "2026-27 so far (held out)")


if __name__ == "__main__":
    main()
