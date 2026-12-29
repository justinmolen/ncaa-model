import sqlite3
import numpy as np
import pandas as pd

with sqlite3.connect("data/ncaab.db") as conn:
    df = pd.read_sql("SELECT * FROM games_backtest", conn)

cols = ["t1_oe", "t1_de", "t1_tempo", "t2_oe", "t2_de", "t2_tempo", "pts1", "pts2"]
print(df[cols].describe().T[["min", "mean", "max"]])

avg_oe = pd.concat([df["t1_oe"], df["t2_oe"]]).mean()
avg_tempo = pd.concat([df["t1_tempo"], df["t2_tempo"]]).mean()
is_neutral = df["context"].str.contains("vs\\.", case=False, na=False)
hca_t2 = np.where(is_neutral, 0.0, 3.2)

exp_tempo = (df["t1_tempo"] * df["t2_tempo"]) / avg_tempo
exp_oe1 = (df["t1_oe"] * df["t2_de"]) / avg_oe
exp_oe2 = (df["t2_oe"] * df["t1_de"]) / avg_oe

pred_pts1 = exp_oe1 * exp_tempo / 100.0 - (hca_t2 / 2.0)
pred_pts2 = exp_oe2 * exp_tempo / 100.0 + (hca_t2 / 2.0)

df["pred_total"] = pred_pts1 + pred_pts2
df["actual_total"] = df["pts1"] + df["pts2"]
df["total_err"] = df["pred_total"] - df["actual_total"]

print(f"\nMean actual total: {df['actual_total'].mean():.1f}")
print(f"Mean pred total:   {df['pred_total'].mean():.1f}")
print(f"Mean bias (pred - actual): {df['total_err'].mean():+.1f}")

print("\n5 worst total misses:")
cols_show = ["game_date", "team1", "team2", "t1_tempo", "t2_tempo", "pts1", "pts2", "actual_total", "pred_total"]
print(df.reindex(df["total_err"].abs().sort_values(ascending=False).index)[cols_show].head(5).to_string(index=False))
