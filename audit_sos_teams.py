from pathlib import Path
import sqlite3
import pandas as pd

downloads = Path.home() / "Downloads"
matches = sorted(downloads.glob("NCAAB SOS & Board Rankings*.csv"))
if not matches:
    raise FileNotFoundError("No NCAAB SOS & Board Rankings CSV found in ~/Downloads")

csv_path = matches[-1]
print("Using CSV:", csv_path.name)
df = pd.read_csv(csv_path)
df["team_raw_clean"] = df["Team"].astype(str).str.strip()

with sqlite3.connect("data/ncaab.db") as conn:
    # 1. Inspect existing alias/override columns so you can plug them in
    alias_cols = [r[1] for r in conn.execute("PRAGMA table_info(team_aliases)").fetchall()]
    override_cols = [r[1] for r in conn.execute("PRAGMA table_info(team_overrides)").fetchall()]
    canon_cols = [r[1] for r in conn.execute("PRAGMA table_info(v_team_profiles_canon)").fetchall()]
    print("team_aliases cols:", alias_cols)
    print("team_overrides cols:", override_cols)
    print("v_team_profiles_canon cols:", canon_cols)

    # 2. Load known canonical names from v_team_profiles_canon (fallback to team_profiles if needed)
    canon_df = pd.read_sql_query("SELECT * FROM v_team_profiles_canon", conn)

canon_col = next((c for c in ["team_canon", "canonical_team", "team"] if c in canon_df.columns), None)
if canon_col is None:
    raise RuntimeError(f"Could not find canonical team column in {list(canon_df.columns)}")

known_canon = set(canon_df[canon_col].dropna().astype(str).str.strip())

# Exact match check first
exact_unmatched = sorted(set(df["team_raw_clean"]) - known_canon)
print(f"Exact unmatched against v_team_profiles_canon.{canon_col}: {len(exact_unmatched)}")
print(exact_unmatched[:40])
