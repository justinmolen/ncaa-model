from pathlib import Path
import sqlite3
import pandas as pd

downloads = Path.home() / "Downloads"
csv_path = sorted(downloads.glob("NCAAB SOS & Board Rankings*.csv"))[-1]
df = pd.read_csv(csv_path)
df["team_raw_clean"] = df["Team"].astype(str).str.strip()

with sqlite3.connect("data/ncaab.db") as conn:
    aliases = dict(
        conn.execute("SELECT raw_name, canon_name FROM team_aliases").fetchall()
    )
    known_canon = {
        r[0].strip()
        for r in conn.execute(
            "SELECT DISTINCT team_canon FROM v_team_profiles_canon WHERE team_canon IS NOT NULL"
        ).fetchall()
    }

    pt_cols = [r[1] for r in conn.execute("PRAGMA table_info(paper_trades)").fetchall()]
    print("paper_trades cols:", pt_cols)

    team_cols = [c for c in pt_cols if "team" in c.lower()]
    paper_teams = set()
    for col in team_cols:
        rows = conn.execute(
            f"SELECT DISTINCT {col} FROM paper_trades WHERE {col} IS NOT NULL"
        ).fetchall()
        paper_teams.update(r[0].strip() for r in rows if isinstance(r[0], str))

df["team_canon"] = df["team_raw_clean"].map(lambda x: aliases.get(x, x))

unmatched_canon = sorted(set(df["team_canon"]) - known_canon)
print("Unmatched vs v_team_profiles_canon:", len(unmatched_canon), unmatched_canon)

if paper_teams:
    missing_paper = sorted(paper_teams - set(df["team_canon"]))
    print("Missing from paper_trades:", len(missing_paper), missing_paper)
else:
    print("No team* columns found in paper_trades; skipping paper_trades diff.")
