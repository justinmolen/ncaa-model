"""Test roster-based preseason ratings against the carry-over baseline.

    python src/18_backtest_preseason.py

The preseason formula is fitted on 2025 only, so 2026 and 2027 are held out.
"""
import collections
import gzip
import importlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

bt = importlib.import_module("16_backtest_pit")
RAW = Path("data/raw/cbbd_rosters")
HALF_LIFE, CARRY = 1e9, 0.9  # chosen by 16_backtest_pit.py


def load(name):
    return json.loads(gzip.decompress((RAW / f"{name}.json.gz").read_bytes()))


def features(season):
    """Per team, using only the roster, last season's stats and recruit ratings."""
    last = collections.defaultdict(list)
    team_minutes = collections.Counter()
    for x in load(f"stats_{season - 1}"):
        last[x["athleteId"]].append(x)
        team_minutes[x["teamId"]] += x["minutes"] or 0
    fresh = collections.Counter()
    for r in load(f"recruits_{season - 1}"):
        if r.get("committedTo"):
            fresh[r["committedTo"]["id"]] += max((r.get("rating") or 0) - 0.7, 0)
    out = {}
    for team in load(f"roster_{season}"):
        t = team["teamId"]
        if not team["players"] or team_minutes[t] < 1000:
            continue
        f = dict(ret_min=0.0, ret_off=0.0, ret_def=0.0, in_off=0.0, in_def=0.0)
        for p in team["players"]:
            for x in last.get(p["id"], []):
                ws = x.get("winShares") or {}
                kind = "ret" if x["teamId"] == t else "in"
                f[f"{kind}_off"] += ws.get("offensive") or 0
                f[f"{kind}_def"] += ws.get("defensive") or 0
                if kind == "ret":
                    f["ret_min"] += (x["minutes"] or 0) / team_minutes[t]
        f["fresh"] = fresh[t]
        out[t] = f
    return out


def design(prev, f, side):
    """side 0 = offense, 1 = defense."""
    key = "off" if side == 0 else "def"
    return [1.0, prev[side], prev[side] * f["ret_min"], f["ret_min"],
            f[f"ret_{key}"], f[f"in_{key}"], f["fresh"]]


def fit(end_prev, end_now, feats):
    coefs = []
    for side in (0, 1):
        teams = [t for t in feats if t in end_prev[0] and t in end_now[0]]
        X = np.array([design(end_prev[0][t], feats[t], side) for t in teams])
        y = np.array([end_now[0][t][side] for t in teams])
        pen = np.diag([0.0] + [1.0] * (X.shape[1] - 1))
        coefs.append(np.linalg.solve(X.T @ X + pen, X.T @ y))
    return coefs


def roster_prior(end_prev, feats, coefs):
    eff, pace = {}, {}
    for t, old in end_prev[0].items():
        if t in feats:
            eff[t] = tuple(float(np.dot(coefs[s], design(old, feats[t], s))) for s in (0, 1))
        else:
            eff[t] = (CARRY * old[0], CARRY * old[1])
        pace[t] = CARRY * end_prev[1][t]
    return eff, pace, end_prev[2]


def main():
    frames = {s: bt.season_frame(s) for s in (2024, 2025, 2026, 2027)}
    _, end24 = bt.run_season(frames[2024], None, 4, HALF_LIFE, CARRY)
    _, end25 = bt.run_season(frames[2025], end24, 4, HALF_LIFE, CARRY)
    feats = {s: features(s) for s in (2025, 2026, 2027)}
    coefs = fit(end24, end25, feats[2025])

    def new_run(penalty):
        end, out = end24, {}
        for s in (2025, 2026, 2027):
            preds, end = bt.run_season(frames[s], roster_prior(end, feats[s], coefs),
                                       penalty, HALF_LIFE, 1.0)
            out[s] = frames[s].merge(preds, on="id")
        return out

    def miss(d):
        return (d.hp - d.ap - d.model).abs().mean()

    penalty = min((2, 4, 8, 16, 32), key=lambda p: miss(new_run(p)[2025]))
    new = new_run(penalty)
    old = bt.run(frames, (4, HALF_LIFE, CARRY), (2024, 2025, 2026, 2027))
    print(f"penalty chosen on 2025: {penalty}")
    print("\nAverage miss in points (same games)")
    for s in (2025, 2026, 2027):
        m = new[s].merge(old[["id", "model"]].rename(columns={"model": "old"}), on="id")
        m = m.dropna(subset=["close"])
        early = pd.to_datetime(m.day).dt.month.isin([11, 12])
        for label, g in (("Nov-Dec", m[early]), ("Jan-Apr", m[~early])):
            if not len(g):
                continue
            act = g.hp - g.ap
            diff = (act - g.model).abs() - (act - g.old).abs()
            res = np.sign(g.model - g.close) * (act - g.close)
            print(f"{s} {label} n={len(g)}: old {(act-g.old).abs().mean():.3f}  "
                  f"new {(act-g.model).abs().mean():.3f} (change {diff.mean():+.3f} "
                  f"+/- {1.96*diff.std()/math.sqrt(len(g)):.3f})  line {(act-g.close).abs().mean():.3f}"
                  f"  | new vs line {100*(res>0).sum()/(res!=0).sum():.1f}%")
    for s, label in ((2026, "2025-26 held out, roster priors"), (2027, "2026-27 held out, roster priors")):
        bt.report(new[s], label)


if __name__ == "__main__":
    main()
