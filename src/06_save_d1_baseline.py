import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

RAW_PATH = Path("data/raw/2027_super_sked.json")
DB_PATH = Path("data/ncaab.db")
CUTOFF_DATE = pd.Timestamp("2026-12-23")

rows = json.loads(RAW_PATH.read_text(encoding="utf-8"))
raw = pd.DataFrame(rows)

df = pd.DataFrame({
    "game_key": raw[0].astype(str),
    "game_date": pd.to_datetime(raw[1], errors="coerce"),
    "context": raw[2].astype(str),
    "team1": raw[8].astype(str),
    "t1_oe": pd.to_numeric(raw[9], errors="coerce"),
    "t1_de": pd.to_numeric(raw[10], errors="coerce"),
    "t1_tempo": pd.to_numeric(raw[13], errors="coerce"),
    "team2": raw[14].astype(str),
    "t2_oe": pd.to_numeric(raw[15], errors="coerce"),
    "t2_de": pd.to_numeric(raw[16], errors="coerce"),
    "t2_tempo": pd.to_numeric(raw[20], errors="coerce"),
    "pts1": pd.to_numeric(raw[27], errors="coerce"),
    "pts2": pd.to_numeric(raw[28], errors="coerce"),
    "p1_prob": pd.to_numeric(raw[52], errors="coerce"),
})

completed = df[
    df["game_date"].notna()
    & (df["game_date"] <= CUTOFF_DATE)
    & df["pts1"].notna()
    & df["pts2"].notna()
].drop_duplicates(subset=["game_key"]).copy()

d1 = completed[(completed["t1_oe"] >= 85) & (completed["t2_oe"] >= 85)].copy()

avg_oe = pd.concat([d1["t1_oe"], d1["t2_oe"]]).mean()
avg_tempo = pd.concat([d1["t1_tempo"], d1["t2_tempo"]]).mean()
is_neutral = d1["context"].str.contains("vs\\.", case=False, na=False)
hca_t2 = np.where(is_neutral, 0.0, 3.2)

exp_tempo = (d1["t1_tempo"] * d1["t2_tempo"]) / avg_tempo
d1["pred_pts1"] = (d1["t1_oe"] * d1["t2_de"] / avg_oe) * exp_tempo / 100.0 - hca_t2 / 2.0
d1["pred_pts2"] = (d1["t2_oe"] * d1["t1_de"] / avg_oe) * exp_tempo / 100.0 + hca_t2 / 2.0
d1["pred_margin"] = d1["pred_pts1"] - d1["pred_pts2"]
d1["actual_margin"] = d1["pts1"] - d1["pts2"]
d1["pred_total"] = d1["pred_pts1"] + d1["pred_pts2"]
d1["actual_total"] = d1["pts1"] + d1["pts2"]
d1["month"] = d1["game_date"].dt.to_period("M").astype(str)

with sqlite3.connect(DB_PATH) as conn:
    out_db = d1.copy()
    out_db["game_date"] = out_db["game_date"].dt.strftime("%Y-%m-%d")
    out_db.to_sql("games_backtest_d1", conn, if_exists="replace", index=False)

print(f"Games: {len(d1)}")
print(f"Margin MAE: {np.mean(np.abs(d1['actual_margin'] - d1['pred_margin'])):.2f}")
print(f"Total MAE:  {np.mean(np.abs(d1['actual_total'] - d1['pred_total'])):.2f}")
print(f"SU Acc:     {np.mean(np.sign(d1['actual_margin']) == np.sign(d1['pred_margin']))*100:.1f}%")
print("\nBy Month:")
for m, g in d1.groupby("month"):
    print(
        f"  {m} (n={len(g)}): Margin MAE={np.mean(np.abs(g['actual_margin']-g['pred_margin'])):.2f}, "
        f"Total MAE={np.mean(np.abs(g['actual_total']-g['pred_total'])):.2f}, "
        f"SU={np.mean(np.sign(g['actual_margin'])==np.sign(g['pred_margin']))*100:.1f}%"
    )
