import math
import sqlite3
import numpy as np
import pandas as pd

DB_PATH = "data/ncaab.db"
SPREAD_SIGMA = 11.2
TOTAL_SIGMA = 19.9
MARGIN_BIAS = 1.48
TOTAL_BIAS = -0.55

with sqlite3.connect(DB_PATH) as conn:
    df = pd.read_sql_query(
        """
        SELECT game_date, month, team1, team2, pred_margin, actual_margin,
               pred_total, actual_total, p1_prob
        FROM games_backtest_d1
        """,
        conn,
    )

margin_err = (df["pred_margin"] - df["actual_margin"]).dropna()
total_err = (df["pred_total"] - df["actual_total"]).dropna()

print(f"Games: {len(df)}")
print(f"Margin err (pred - actual): mean={margin_err.mean():+.2f} (configured bias {MARGIN_BIAS:+.2f}), std={margin_err.std():.2f} (sigma {SPREAD_SIGMA})")
print(f"Total  err (pred - actual): mean={total_err.mean():+.2f} (configured bias {TOTAL_BIAS:+.2f}), std={total_err.std():.2f} (sigma {TOTAL_SIGMA})")

if "p1_prob" in df.columns:
    sub = df[["p1_prob", "actual_margin"]].dropna()
    p = np.clip(sub["p1_prob"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
    y = (sub["actual_margin"].to_numpy(dtype=float) > 0).astype(float)
    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    print(f"p1_prob win-calibration: Brier={brier:.5f}, LogLoss={logloss:.5f}")

print("\nBy month (margin/total bias & RMSE):")
by_m = (
    df.assign(
        m_err=df["pred_margin"] - df["actual_margin"],
        t_err=df["pred_total"] - df["actual_total"],
    )
    .groupby("month", dropna=False)
    .agg(
        n=("m_err", "count"),
        m_bias=("m_err", "mean"),
        m_rmse=("m_err", lambda s: float(np.sqrt(np.mean(np.square(s))))),
        t_bias=("t_err", "mean"),
        t_rmse=("t_err", lambda s: float(np.sqrt(np.mean(np.square(s))))),
    )
    .round(2)
)
print(by_m.to_string())
