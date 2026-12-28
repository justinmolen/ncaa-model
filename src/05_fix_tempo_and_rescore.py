import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

rows = json.loads(Path("data/raw/2027_super_sked.json").read_text(encoding="utf-8"))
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
    "t2_tempo_19": pd.to_numeric(raw[19], errors="coerce"),
    "t2_tempo_20": pd.to_numeric(raw[20], errors="coerce"),
    "pts1": pd.to_numeric(raw[27], errors="coerce"),
    "pts2": pd.to_numeric(raw[28], errors="coerce"),
    "p1_prob": pd.to_numeric(raw[52], errors="coerce"),
})

completed = df[
    df["game_date"].notna()
    & (df["game_date"] <= pd.Timestamp("2026-12-23"))
    & df["pts1"].notna()
    & df["pts2"].notna()
].drop_duplicates(subset=["game_key"]).copy()

print("Tempo candidate means (all completed):")
print(completed[["t1_tempo", "t2_tempo_19", "t2_tempo_20"]].mean())

# D1-like filter (removes most non-D1 exhibition/mismatch blowouts)
d1 = completed[(completed["t1_oe"] >= 85) & (completed["t2_oe"] >= 85)].copy()
print(f"\nFiltered rows: {len(d1)} / {len(completed)}")

for col_name in ["t2_tempo_19", "t2_tempo_20"]:
    avg_oe = pd.concat([d1["t1_oe"], d1["t2_oe"]]).mean()
    avg_t = pd.concat([d1["t1_tempo"], d1[col_name]]).mean()
    is_neutral = d1["context"].str.contains("vs\\.", case=False, na=False)
    hca_t2 = np.where(is_neutral, 0.0, 3.2)

    exp_t = (d1["t1_tempo"] * d1[col_name]) / avg_t
    p1 = (d1["t1_oe"] * d1["t2_de"] / avg_oe) * exp_t / 100.0 - hca_t2 / 2.0
    p2 = (d1["t2_oe"] * d1["t1_de"] / avg_oe) * exp_t / 100.0 + hca_t2 / 2.0

    margin_mae = np.mean(np.abs((d1["pts1"] - d1["pts2"]) - (p1 - p2)))
    total_mae = np.mean(np.abs((d1["pts1"] + d1["pts2"]) - (p1 + p2)))
    bias = np.mean((p1 + p2) - (d1["pts1"] + d1["pts2"]))
    print(f"Using {col_name}: Margin MAE={margin_mae:.2f}, Total MAE={total_mae:.2f}, Total Bias={bias:+.2f}")
