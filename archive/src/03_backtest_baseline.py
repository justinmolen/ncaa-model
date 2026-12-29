import json
import re
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

RAW_PATH = Path("data/raw/2027_super_sked.json")
DB_PATH = Path("data/ncaab.db")
CUTOFF_DATE = pd.Timestamp("2026-12-23")

rows = json.loads(RAW_PATH.read_text(encoding="utf-8"))
df = pd.DataFrame(rows)

out = pd.DataFrame({
    "game_key": df[0].astype(str),
    "game_date": pd.to_datetime(df[1], errors="coerce"),
    "context": df[2].astype(str),
    "team1": df[8].astype(str),
    "t1_oe": pd.to_numeric(df[9], errors="coerce"),
    "t1_de": pd.to_numeric(df[10], errors="coerce"),
    "t1_tempo": pd.to_numeric(df[13], errors="coerce"),
    "team2": df[14].astype(str),
    "t2_oe": pd.to_numeric(df[15], errors="coerce"),
    "t2_de": pd.to_numeric(df[16], errors="coerce"),
    "t2_tempo": pd.to_numeric(df[19], errors="coerce"),
    "pts1": pd.to_numeric(df[27], errors="coerce"),
    "pts2": pd.to_numeric(df[28], errors="coerce"),
    "p1_prob": pd.to_numeric(df[52], errors="coerce"),
    "p2_prob": pd.to_numeric(df[53], errors="coerce"),
    "summary_col4": df[4].astype(str),
})

# Keep completed games up to Dec 23, 2026
completed = out[
    out["game_date"].notna()
    & (out["game_date"] <= CUTOFF_DATE)
    & out["pts1"].notna()
    & out["pts2"].notna()
].copy()

# Deduplicate by game_key in case of mirror rows
completed = completed.drop_duplicates(subset=["game_key"]).reset_index(drop=True)

# Save to SQLite (replace table for clean Phase 1 rebuilds)
with sqlite3.connect(DB_PATH) as conn:
    completed_db = completed.copy()
    completed_db["game_date"] = completed_db["game_date"].dt.strftime("%Y-%m-%d")
    completed_db.to_sql("games_backtest", conn, if_exists="replace", index=False)

# Simple multiplicative efficiency + tempo baseline (using D1 means from this slice)
avg_oe = pd.concat([completed["t1_oe"], completed["t2_oe"]]).mean()
avg_tempo = pd.concat([completed["t1_tempo"], completed["t2_tempo"]]).mean()

# Neutral site check from context string (" vs. " vs " at ")
is_neutral = completed["context"].str.contains("vs\\.", case=False, na=False)
# In super_sked, 'at' usually means team1 is away at team2 (home court ~ +3.2 to team2)
hca_t2 = np.where(is_neutral, 0.0, 3.2)

exp_tempo = (completed["t1_tempo"] * completed["t2_tempo"]) / avg_tempo
exp_oe1 = (completed["t1_oe"] * completed["t2_de"]) / avg_oe
exp_oe2 = (completed["t2_oe"] * completed["t1_de"]) / avg_oe

pred_pts1 = exp_oe1 * exp_tempo / 100.0 - (hca_t2 / 2.0)
pred_pts2 = exp_oe2 * exp_tempo / 100.0 + (hca_t2 / 2.0)

actual_margin = completed["pts1"] - completed["pts2"]
pred_margin = pred_pts1 - pred_pts2
actual_total = completed["pts1"] + completed["pts2"]
pred_total = pred_pts1 + pred_pts2

margin_mae = np.mean(np.abs(actual_margin - pred_margin))
total_mae = np.mean(np.abs(actual_total - pred_total))
su_acc = np.mean(np.sign(actual_margin) == np.sign(pred_margin))

# Brier score using p1_prob if available
valid_p = completed["p1_prob"].notna()
actual_win1 = (actual_margin > 0).astype(float)
brier = np.mean((completed.loc[valid_p, "p1_prob"] - actual_win1.loc[valid_p]) ** 2)

print(f"Saved {len(completed)} completed games through {CUTOFF_DATE.date()} to {DB_PATH}")
print(f"Margin MAE:          {margin_mae:.2f} pts")
print(f"Total MAE:           {total_mae:.2f} pts")
print(f"Straight-Up Acc:     {su_acc * 100:.1f}%")
print(f"Brier Score (col52): {brier:.4f}")
