"""Can we predict how a spread moves from open to close?

    PYTHONPATH=src python src/21_backtest_line_movement.py

Fitted on 2025-26, tested on 2026-27. Open and close come from the same book.
"""
import collections
import importlib
import math

import numpy as np
import pandas as pd

bt = importlib.import_module("16_backtest_pit")
pre = importlib.import_module("18_backtest_preseason")
BOOKS = ("Draft Kings", "Bovada", "ESPN BET")
# A model-to-open gap this large is usually a bad line (often a flipped sign)
MAX_GAP = 10.0


def same_book_lines(season):
    out = {}
    for r in bt.load(season, "lines"):
        quoted = {x["provider"]: x for x in r.get("lines") or []}
        for book in BOOKS:
            x = quoted.get(book, {})
            h, a, sp = x.get("homeMoneyline"), x.get("awayMoneyline"), x.get("spread")
            if h and a and sp is not None and abs(sp) >= 4 and (h < a) != (sp < 0):
                continue  # spread and moneyline disagree on the favorite
            if x.get("spread") is not None and x.get("spreadOpen") is not None:
                move = x["spreadOpen"] - x["spread"]
                if abs(move) <= 12:  # bigger jumps are almost certainly bad data
                    out[r["gameId"]] = (-x["spreadOpen"], -x["spread"])
                    break
    return out


def add_history(df):
    """Each team's recent line moves and results against the line, from earlier days only."""
    moves, beats = collections.defaultdict(list), collections.defaultdict(list)
    rows = {}
    for _, games in df.groupby("day"):
        for g in games.itertuples():
            avg = lambda d, t: sum(d[t][-5:]) / (len(d[t][-5:]) + 2)
            rows[g.id] = (avg(moves, g.home) - avg(moves, g.away),
                          avg(beats, g.home) - avg(beats, g.away))
        for g in games.itertuples():
            beat = float(np.clip(g.hp - g.ap - g.closing, -20, 20))
            moves[g.home].append(g.closing - g.opening)
            moves[g.away].append(g.opening - g.closing)
            beats[g.home].append(beat)
            beats[g.away].append(-beat)
    df["past_moves"] = [rows[i][0] for i in df.id]
    df["past_beats"] = [rows[i][1] for i in df.id]
    return df


def design(d, which):
    gap = d.model - d.opening
    cols = [np.ones(len(d)), gap]
    if which == "full":
        early = d.day.map(lambda x: x.month in (11, 12)).astype(float)
        cols += [np.clip(gap, -3, 3), gap * early, d.opening, d.site,
                 d.past_moves, d.past_beats]
    return np.column_stack(cols)


def predictions(lag):
    frames = {s: bt.season_frame(s) for s in (2024, 2025, 2026, 2027)}
    _, end24 = bt.run_season(frames[2024], None, 4, pre.HALF_LIFE, pre.CARRY)
    _, end25 = bt.run_season(frames[2025], end24, 4, pre.HALF_LIFE, pre.CARRY)
    feats = {s: pre.features(s) for s in (2025, 2026, 2027)}
    coefs = pre.fit(end24, end25, feats[2025])
    end, out = end24, {}
    for s in (2025, 2026, 2027):
        preds, end = bt.run_season(frames[s], pre.roster_prior(end, feats[s], coefs),
                                   8, pre.HALF_LIFE, 1.0, lag=lag)
        d = frames[s].merge(preds, on="id")
        lines = same_book_lines(s)
        d = d[d.id.isin(lines)].copy()
        d["opening"] = [lines[i][0] for i in d.id]
        d["closing"] = [lines[i][1] for i in d.id]
        suspect = (d.model - d.opening).abs() >= MAX_GAP
        print(f"{s}: dropped {int(suspect.sum())} games with a {MAX_GAP:g}+ point gap")
        out[s] = add_history(d[~suspect].copy())
    return out


def main():
    for lag in (0, 1):
        data = predictions(lag)
        train, test = data[2026], data[2027]
        print(f"\n######## model sees games up to {lag + 1} day(s) before ########")
        print(f"games: fit {len(train)}, test {len(test)}; "
              f"average move {abs(test.closing - test.opening).mean():.2f} pts")
        for which in ("gap only", "full"):
            X = design(train, which)
            w = np.linalg.lstsq(X, (train.closing - train.opening).to_numpy(), rcond=None)[0]
            for season, d in ((2026, train), (2027, test)):
                pred = design(d, which) @ w
                move = (d.closing - d.opening).to_numpy()
                r2 = 1 - ((move - pred) ** 2).sum() / (move ** 2).sum()
                print(f"\n{which:8s} {season}{' (fit)' if season == 2026 else ' (held out)'}: "
                      f"share of movement explained {r2:+.1%}")
                for t in (0.5, 1.0, 1.5):
                    pick = np.abs(pred) >= t
                    if pick.sum() < 20:
                        continue
                    side = np.sign(pred[pick])
                    clv = side * move[pick]
                    res = side * ((d.hp - d.ap - d.opening).to_numpy()[pick])
                    wins, losses = (res > 0).sum(), (res < 0).sum()
                    print(f"  predicted move>={t}: n={pick.sum():4d}  moved our way {(clv > 0).mean():.0%}, "
                          f"against {(clv < 0).mean():.0%}, average CLV {clv.mean():+.2f} "
                          f"+/- {1.96 * clv.std() / math.sqrt(len(clv)):.2f}  |  "
                          f"at open: {wins}-{losses} = {wins / (wins + losses):.1%}")


if __name__ == "__main__":
    main()
