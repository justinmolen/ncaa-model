import math
import sqlite3
import numpy as np
import pandas as pd

DB_PATH = "data/ncaab.db"
SPREAD_SIGMA = 11.2
TOTAL_SIGMA = 19.9
MARGIN_BIAS = 1.48
TOTAL_BIAS = -0.55
ASSUMED_ODDS = -110.0


def norm_cdf(x: np.ndarray) -> np.ndarray:
    vec_erf = np.vectorize(math.erf)
    return 0.5 * (1.0 + vec_erf(x / math.sqrt(2.0)))


def pick_col(cols: set[str], candidates: list[str]) -> str | None:
    for c in candidates:
        if c in cols:
            return c
    return None


def american_to_decimal(odds: float) -> float:
    return 1.0 + odds / 100.0 if odds >= 0 else 1.0 + 100.0 / abs(odds)


with sqlite3.connect(DB_PATH) as conn:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(games_backtest_d1)").fetchall()}
    spread_mkt = pick_col(cols, ["closing_spread", "market_spread", "spread_line", "home_spread"])
    spread_mod = pick_col(cols, ["model_spread", "pred_spread", "ewma_spread"])
    spread_act = pick_col(cols, ["actual_margin", "home_margin", "margin_diff"])

    total_mkt = pick_col(cols, ["closing_total", "market_total", "total_line"])
    total_mod = pick_col(cols, ["model_total", "pred_total", "ewma_total"])
    total_act = pick_col(cols, ["actual_total", "total_points"])

    df = pd.read_sql_query("SELECT * FROM games_backtest_d1", conn)

weights = [round(w * 0.05, 2) for w in range(0, 20)]
dec = american_to_decimal(ASSUMED_ODDS)
rows = []

for w in weights:
    probs, outcomes, evs = [], [], []

    if spread_mkt and spread_mod and spread_act:
        sub = df[[spread_mkt, spread_mod, spread_act]].dropna()
        mkt = sub[spread_mkt].to_numpy(dtype=float)
        mod = sub[spread_mod].to_numpy(dtype=float) - MARGIN_BIAS
        act = sub[spread_act].to_numpy(dtype=float)
        fair = w * mkt + (1.0 - w) * mod
        p = np.clip(norm_cdf((fair - mkt) / SPREAD_SIGMA), 1e-6, 1.0 - 1e-6)
        y = (act + mkt > 0).astype(float)
        probs.append(p)
        outcomes.append(y)
        evs.append(p * dec - 1.0)

    if total_mkt and total_mod and total_act:
        sub = df[[total_mkt, total_mod, total_act]].dropna()
        mkt = sub[total_mkt].to_numpy(dtype=float)
        mod = sub[total_mod].to_numpy(dtype=float) - TOTAL_BIAS
        act = sub[total_act].to_numpy(dtype=float)
        fair = w * mkt + (1.0 - w) * mod
        p = np.clip(norm_cdf((fair - mkt) / TOTAL_SIGMA), 1e-6, 1.0 - 1e-6)
        y = (act > mkt).astype(float)
        probs.append(p)
        outcomes.append(y)
        evs.append(p * dec - 1.0)

    if not probs:
        print("Could not auto-detect spread/total columns in games_backtest_d1.")
        print("Available columns:", sorted(cols))
        break

    p_all = np.concatenate(probs)
    y_all = np.concatenate(outcomes)
    ev_all = np.concatenate(evs)

    brier = float(np.mean((p_all - y_all) ** 2))
    logloss = float(-np.mean(y_all * np.log(p_all) + (1.0 - y_all) * np.log(1.0 - p_all)))
    rows.append({
        "weight": w,
        "n_obs": len(p_all),
        "brier": round(brier, 5),
        "log_loss": round(logloss, 5),
        "mean_ev_pct": round(float(np.mean(ev_all) * 100.0), 3),
    })

if rows:
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    best = res.sort_values(["log_loss", "brier"]).iloc[0]
    print(
        f"\nBest by log-loss: MARKET_ANCHOR_WEIGHT={best['weight']} "
        f"(log_loss={best['log_loss']}, brier={best['brier']}, mean_ev={best['mean_ev_pct']}%)"
    )
