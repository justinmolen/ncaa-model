"""Do missing regulars explain model misses, and does the betting line miss them too?

    PYTHONPATH=src python src/24_backtest_absences.py

Point values are fitted on 2025 only, so 2026 and 2027 are held out.
"actual" uses who really sat (only knowable afterwards, unless announced).
"known" uses only regulars who had already missed the team's previous game.
"""
import collections
import importlib
import math

import numpy as np
import pandas as pd

bt = importlib.import_module("16_backtest_pit")
pre = importlib.import_module("18_backtest_preseason")
SEASONS = (2025, 2026, 2027)


def box_scores(season):
    """(game, team) -> {player id: minutes}, skipping incomplete box scores."""
    out = {}
    for r in bt.load(season, "games_players"):
        mins = {p["athleteId"]: p["minutes"] for p in r["players"] if p.get("minutes")}
        if sum(mins.values()) >= 185:
            out[(r["gameId"], r["teamId"])] = mins
    return out


def regulars(window):
    """Players averaging 15+ minutes when they play, seen in the last 3 games."""
    seen = collections.defaultdict(list)
    for game in window:
        for p, m in game.items():
            seen[p].append(m)
    recent = set().union(*window[-3:])
    return {p: sum(v) / len(v) for p, v in seen.items()
            if p in recent and sum(v) / len(v) >= 15 and len(v) >= 2}


def absences(df, box):
    """Per game: missing regulars in 'full players' (expected minutes / 40)."""
    history = collections.defaultdict(list)
    rows, carried = {}, []
    for _, games in df.groupby("day"):
        for g in games.itertuples():
            vals = {}
            for side, team in (("home", g.home), ("away", g.away)):
                past, today = history[team], box.get((g.id, team))
                actual = known = np.nan
                if len(past) >= 4:
                    if today:
                        actual = sum(m for p, m in regulars(past[-6:]).items() if p not in today) / 40
                    out = {p: m for p, m in regulars(past[-7:-1]).items() if p not in past[-1]}
                    known = sum(out.values()) / 40
                    if today:
                        carried += [p not in today for p in out]
                vals[side] = (actual, known)
            rows[g.id] = tuple(vals["away"][i] - vals["home"][i] for i in (0, 1))
        for g in games.itertuples():
            for team in (g.home, g.away):
                if (g.id, team) in box:
                    history[team].append(box[(g.id, team)])
    df["actual"] = [rows[i][0] for i in df.id]
    df["known"] = [rows[i][1] for i in df.id]
    return df, np.mean(carried)


def slope(x, y):
    x, y = x - x.mean(), y - y.mean()
    b = (x @ y) / (x @ x)
    se = math.sqrt(((y - b * x) ** 2).sum() / (len(x) - 2) / (x @ x))
    return b, 1.96 * se


def record(side, result):
    w, l = int((side * result > 0).sum()), int((side * result < 0).sum())
    return f"{w}-{l} = {w / max(w + l, 1):.1%}"


def main():
    frames = {s: bt.season_frame(s) for s in (2024, *SEASONS)}
    _, end24 = bt.run_season(frames[2024], None, 4, pre.HALF_LIFE, pre.CARRY)
    _, end25 = bt.run_season(frames[2025], end24, 4, pre.HALF_LIFE, pre.CARRY)
    feats = {s: pre.features(s) for s in SEASONS}
    coefs = pre.fit(end24, end25, feats[2025])
    end, data = end24, {}
    for s in SEASONS:
        preds, end = bt.run_season(frames[s], pre.roster_prior(end, feats[s], coefs),
                                   8, pre.HALF_LIFE, 1.0)
        d, again = absences(frames[s].merge(preds, on="id"), box_scores(s))
        data[s] = d.assign(margin=d.hp - d.ap)
        print(f"{s}: a regular who missed the last game also missed this one {again:.0%} of the time")

    for which in ("actual", "known"):
        print(f"\n######## {which} absences ########")
        d = data[2025].dropna(subset=[which])
        points = slope(d[which].to_numpy(), (d.margin - d.model).to_numpy())[0]
        print(f"one missing 40-minute player = {points:.2f} pts (fitted on 2025)")
        for s in SEASONS:
            d = data[s].dropna(subset=[which, "close", "open"])
            x = d[which].to_numpy()
            adj = d.model + points * x
            diff = (d.margin - adj).abs() - (d.margin - d.model).abs()
            hit = np.abs(x) >= 0.5
            print(f"\n{s}: {len(d)} games, {hit.sum()} with a half-player or bigger imbalance")
            for label, y in (("model miss", d.margin - d.model), ("opening line miss", d.margin - d.open),
                             ("closing line miss", d.margin - d.close),
                             ("line move open->close", d.close - d.open)):
                b, ci = slope(x, y.to_numpy())
                print(f"   {label:22s} {b:+.2f} +/- {ci:.2f} pts per missing player")
            print(f"   model average miss change after adjusting: {diff.mean():+.3f} "
                  f"+/- {1.96 * diff.std() / math.sqrt(len(d)):.3f}")
            res = (d.margin - d.open).to_numpy()
            print(f"   fade the shorthanded team at the open: {record(np.sign(x[hit]), res[hit])}")
            for name, m in (("model", d.model), ("adjusted", adj)):
                gap = (m - d.open).to_numpy()
                pick = (np.abs(gap) >= 6) & (np.abs(gap) < 10)
                print(f"   {name:8s} 6+ points off the open: {record(np.sign(gap[pick]), res[pick])}")


if __name__ == "__main__":
    main()
