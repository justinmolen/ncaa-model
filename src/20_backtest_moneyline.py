"""Would positive-EV moneyline bets have paid? Settings fitted on 2025 only.

    PYTHONPATH=src python src/20_backtest_moneyline.py
"""
import importlib
import math

import numpy as np
import pandas as pd

bt = importlib.import_module("16_backtest_pit")
pre = importlib.import_module("18_backtest_preseason")
BOOKS = ("Draft Kings", "ESPN BET", "Bovada")  # first one quoting both sides


def prices(season):
    out = {}
    for r in bt.load(season, "lines"):
        quoted = {x["provider"]: (x.get("homeMoneyline"), x.get("awayMoneyline"))
                  for x in r.get("lines") or []}
        for book in BOOKS:
            h, a = quoted.get(book, (None, None))
            if h and a and abs(h) >= 100 and abs(a) >= 100:
                overround = sum(1 / decimal(v) for v in (h, a))
                if 1.0 < overround < 1.15:  # drop broken quotes
                    out[r["gameId"]] = (h, a)
                    break
    return out


def decimal(american):
    return 1 + (american / 100 if american > 0 else 100 / -american)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def logistic_fit(X, y):
    w = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w))
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(len(w))
        w += np.linalg.solve(H, X.T @ (y - p))
    return w


def logloss(p, y):
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def main():
    frames = {s: bt.season_frame(s) for s in (2024, 2025, 2026, 2027)}
    _, end24 = bt.run_season(frames[2024], None, 4, pre.HALF_LIFE, pre.CARRY)
    _, end25 = bt.run_season(frames[2025], end24, 4, pre.HALF_LIFE, pre.CARRY)
    feats = {s: pre.features(s) for s in (2025, 2026, 2027)}
    coefs = pre.fit(end24, end25, feats[2025])
    end, data = end24, {}
    for s in (2025, 2026, 2027):
        preds, end = bt.run_season(frames[s], pre.roster_prior(end, feats[s], coefs),
                                   8, pre.HALF_LIFE, 1.0)
        d = frames[s].merge(preds, on="id")
        px = prices(s)
        print(f"{s}: moneylines on {d.id.isin(px).sum()} of {len(d)} games")
        d = d[d.id.isin(px)].copy()
        d["ml_home"] = [px[i][0] for i in d.id]
        d["ml_away"] = [px[i][1] for i in d.id]
        ih, ia = 1 / d.ml_home.map(decimal), 1 / d.ml_away.map(decimal)
        d["market"] = ih / (ih + ia)
        d["win"] = (d.hp > d.ap).astype(float)
        data[s] = d

    train = data[2025]
    X = np.c_[np.ones(len(train)), train.model]
    alone = logistic_fit(X, train.win.to_numpy())
    X = np.c_[np.ones(len(train)), logit(train.market), train.model / 10]
    blend = logistic_fit(X, train.win.to_numpy())
    print(f"blend weights (const, market, model per 10 pts): {np.round(blend, 3)}")

    for s in (2025, 2026, 2027):
        d = data[s]
        p_model = 1 / (1 + np.exp(-(alone[0] + alone[1] * d.model)))
        p_blend = 1 / (1 + np.exp(-(np.c_[np.ones(len(d)), logit(d.market), d.model / 10] @ blend)))
        print(f"\n=== {s}{' (fitted on this)' if s == 2025 else ' (held out)'} ===")
        print(f"log-loss, lower is better: model {logloss(p_model, d.win):.4f}  "
              f"market {logloss(d.market, d.win):.4f}  blend {logloss(p_blend, d.win):.4f}")
        for name, p in (("model", p_model), ("blend", p_blend)):
            p = np.asarray(p)
            dh, da = d.ml_home.map(decimal).to_numpy(), d.ml_away.map(decimal).to_numpy()
            home = p * dh >= (1 - p) * da
            price = np.where(home, dh, da)
            ev = np.where(home, p, 1 - p) * price - 1
            won = np.where(home, d.win, 1 - d.win)
            for label, mask in (("all", price > 0), ("favorites", price < 2),
                                ("dogs to +300", (price >= 2) & (price <= 4)),
                                ("long shots", price > 4)):
                for t in (0.03, 0.10):
                    pick = (ev >= t) & mask
                    n = int(pick.sum())
                    if n < 20:
                        continue
                    profit = np.where(won[pick] == 1, price[pick] - 1, -1.0)
                    print(f"  {name} EV>={t:.0%} {label:13s} bets={n:5d} won={won[pick].mean():.1%} "
                          f"return={profit.mean():+.1%} +/- {1.96*profit.std()/math.sqrt(n):.1%}")


if __name__ == "__main__":
    main()
