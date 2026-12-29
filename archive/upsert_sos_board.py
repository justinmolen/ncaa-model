from pathlib import Path
import sqlite3
import pandas as pd

AS_OF_DATE = "2026-12-25"
DB_PATH = Path("data/ncaab.db")

downloads = Path.home() / "Downloads"
csv_path = sorted(downloads.glob("NCAAB SOS & Board Rankings*.csv"))[-1]

df = pd.read_csv(csv_path)
df["team_raw"] = df["Team"].astype(str).str.strip()

for col in ["Net Rating", "SOS Net"]:
    if col in df.columns:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace("\u2212", "-", regex=False).str.replace("+", "", regex=False),
            errors="coerce",
        )

for col in [c for c in df.columns if "Rank" in c and c != "Rank"]:
    df[col] = pd.to_numeric(df[col].astype(str).str.lstrip("#"), errors="coerce")

with sqlite3.connect(DB_PATH) as conn:
    aliases = dict(conn.execute("SELECT raw_name, canon_name FROM team_aliases").fetchall())
    df["team_canon"] = df["team_raw"].map(lambda x: aliases.get(x, x))

    conn.execute("""
        CREATE TABLE IF NOT EXISTS sos_board_rankings (
            as_of_date TEXT NOT NULL,
            team_canon TEXT NOT NULL,
            team_raw TEXT NOT NULL,
            board_rank INTEGER,
            conference TEXT,
            off_rating REAL,
            off_rank INTEGER,
            def_rating REAL,
            def_rank INTEGER,
            net_rating REAL,
            net_rank INTEGER,
            sos_off REAL,
            sos_off_rank INTEGER,
            sos_def REAL,
            sos_def_rank INTEGER,
            sos_pts REAL,
            sos_pts_rank INTEGER,
            sos_net REAL,
            sos_net_rank INTEGER,
            PRIMARY KEY (as_of_date, team_canon)
        )
    """)

    rows = [
        (
            AS_OF_DATE,
            r["team_canon"],
            r["team_raw"],
            None if pd.isna(r["Rank"]) else int(r["Rank"]),
            r["Conference"],
            None if pd.isna(r["Off Rating"]) else float(r["Off Rating"]),
            None if pd.isna(r["Off Rank"]) else int(r["Off Rank"]),
            None if pd.isna(r["Def Rating"]) else float(r["Def Rating"]),
            None if pd.isna(r["Def Rank"]) else int(r["Def Rank"]),
            None if pd.isna(r["Net Rating"]) else float(r["Net Rating"]),
            None if pd.isna(r["Net Rank"]) else int(r["Net Rank"]),
            None if pd.isna(r["SOS Off"]) else float(r["SOS Off"]),
            None if pd.isna(r["SOS Off Rank"]) else int(r["SOS Off Rank"]),
            None if pd.isna(r["SOS Def"]) else float(r["SOS Def"]),
            None if pd.isna(r["SOS Def Rank"]) else int(r["SOS Def Rank"]),
            None if pd.isna(r["SOS Pts"]) else float(r["SOS Pts"]),
            None if pd.isna(r["SOS Pts Rank"]) else int(r["SOS Pts Rank"]),
            None if pd.isna(r["SOS Net"]) else float(r["SOS Net"]),
            None if pd.isna(r["SOS Net Rank"]) else int(r["SOS Net Rank"]),
        )
        for _, r in df.iterrows()
    ]

    conn.executemany("""
        INSERT INTO sos_board_rankings (
            as_of_date, team_canon, team_raw, board_rank, conference,
            off_rating, off_rank, def_rating, def_rank, net_rating, net_rank,
            sos_off, sos_off_rank, sos_def, sos_def_rank,
            sos_pts, sos_pts_rank, sos_net, sos_net_rank
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(as_of_date, team_canon) DO UPDATE SET
            team_raw = excluded.team_raw,
            board_rank = excluded.board_rank,
            conference = excluded.conference,
            off_rating = excluded.off_rating,
            off_rank = excluded.off_rank,
            def_rating = excluded.def_rating,
            def_rank = excluded.def_rank,
            net_rating = excluded.net_rating,
            net_rank = excluded.net_rank,
            sos_off = excluded.sos_off,
            sos_off_rank = excluded.sos_off_rank,
            sos_def = excluded.sos_def,
            sos_def_rank = excluded.sos_def_rank,
            sos_pts = excluded.sos_pts,
            sos_pts_rank = excluded.sos_pts_rank,
            sos_net = excluded.sos_net,
            sos_net_rank = excluded.sos_net_rank
    """, rows)

    count = conn.execute(
        "SELECT COUNT(*) FROM sos_board_rankings WHERE as_of_date = ?", (AS_OF_DATE,)
    ).fetchone()[0]
    print(f"Upserted rows for {AS_OF_DATE}: {count}")
