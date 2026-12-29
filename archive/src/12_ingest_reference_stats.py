import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

DB_PATH = Path("data/ncaab.db")
CSV_DROP_DIR = Path("data/imports")
CBBD_MONTHLY_LIMIT = 1000
CBBD_RESERVE_BUFFER = 50  # Keep headroom for manual checks / shared CFB usage

PROFILE_EXTRA_COLS: dict[str, str] = {
    "off_rating": "REAL",
    "def_rating": "REAL",
    "tempo": "REAL",
    "opp_efg_pct": "REAL",
    "opp_to_rate": "REAL",
    "opp_orb_rate": "REAL",
    "opp_ftr": "REAL",
}

PROFILE_VALUE_COLS: list[str] = [
    "efg_pct",
    "to_rate",
    "orb_rate",
    "ftr",
    "three_pa_rate",
    "sos_rating",
    "off_rating",
    "def_rating",
    "tempo",
    "opp_efg_pct",
    "opp_to_rate",
    "opp_orb_rate",
    "opp_ftr",
]


def ensure_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS api_usage_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            month_yyyymm TEXT NOT NULL,
            provider TEXT NOT NULL,
            endpoint TEXT NOT NULL,
            params_hash TEXT NOT NULL,
            status_code INTEGER,
            fetched_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS team_profiles (
            season INTEGER NOT NULL,
            team TEXT NOT NULL,
            as_of_date TEXT NOT NULL,
            source TEXT NOT NULL,
            efg_pct REAL,
            to_rate REAL,
            orb_rate REAL,
            ftr REAL,
            three_pa_rate REAL,
            sos_rating REAL,
            raw_json TEXT,
            ingested_at TEXT NOT NULL,
            PRIMARY KEY (season, team, as_of_date, source)
        );
        """
    )
    migrate_team_profiles(conn)


def migrate_team_profiles(conn: sqlite3.Connection) -> list[str]:
    """Idempotently add rating, pace, and opponent Four Factors columns."""
    existing = {row[1] for row in conn.execute("PRAGMA table_info(team_profiles)")}
    added: list[str] = []
    for col, col_type in PROFILE_EXTRA_COLS.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE team_profiles ADD COLUMN {col} {col_type}")
            added.append(col)
    return added


def month_calls_used(conn: sqlite3.Connection, provider: str, month_key: str) -> int:
    row = conn.execute(
        "SELECT COUNT(*) FROM api_usage_log WHERE provider = ? AND month_yyyymm = ?",
        (provider, month_key),
    ).fetchone()
    return int(row[0]) if row else 0


def can_spend_quota(conn: sqlite3.Connection, provider: str, limit: int, buffer: int) -> bool:
    month_key = datetime.now(timezone.utc).strftime("%Y%m")
    return (month_calls_used(conn, provider, month_key) + buffer) < limit


def normalize_teams(df: pd.DataFrame, overrides: dict[str, str]) -> pd.DataFrame:
    out = df.copy()
    out["team"] = out["team"].astype(str).map(lambda name: overrides.get(name, name))
    return out


def _normalize_rate_col(df: pd.DataFrame, col: str) -> None:
    if col not in df.columns:
        return
    vals = pd.to_numeric(df[col], errors="coerce")
    non_null = vals.dropna()
    if not non_null.empty and non_null.max() <= 1.0:
        df[col] = (vals * 100.0).round(2)
    else:
        df[col] = vals


def load_csv_candidates(csv_dir: Path, overrides: dict[str, str]) -> pd.DataFrame:
    """Load CBBD/reference CSV exports dropped into data/imports/ with header aliases."""
    if not csv_dir.exists():
        return pd.DataFrame()

    rename_map = {
        "Team": "team",
        "Season": "season",
        "TeamStats FourFactors EffectiveFieldGoalPct": "efg_pct",
        "TeamStats FourFactors TurnoverRatio": "to_rate",
        "TeamStats FourFactors OffensiveReboundPct": "orb_rate",
        "TeamStats FourFactors FreeThrowRate": "ftr",
        "TeamStats Rating": "off_rating",
        "OpponentStats Rating": "def_rating",
        "Pace": "tempo",
        "OpponentStats FourFactors EffectiveFieldGoalPct": "opp_efg_pct",
        "OpponentStats FourFactors TurnoverRatio": "opp_to_rate",
        "OpponentStats FourFactors OffensiveReboundPct": "opp_orb_rate",
        "OpponentStats FourFactors FreeThrowRate": "opp_ftr",
    }

    frames = []
    for path in sorted(csv_dir.glob("*.csv")):
        df = pd.read_csv(path)
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
        if "team" not in df.columns:
            continue

        if "three_pa_rate" not in df.columns and {
            "TeamStats ThreePointFieldGoals Attempted",
            "TeamStats FieldGoals Attempted",
        }.issubset(df.columns):
            fga = pd.to_numeric(df["TeamStats FieldGoals Attempted"], errors="coerce")
            tpa = pd.to_numeric(df["TeamStats ThreePointFieldGoals Attempted"], errors="coerce")
            df["three_pa_rate"] = (tpa / fga.replace(0, pd.NA)).round(4)

        _normalize_rate_col(df, "to_rate")
        _normalize_rate_col(df, "opp_to_rate")

        df = normalize_teams(df, overrides)
        df["source"] = f"csv:{path.name}"
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_cbbd_if_needed(
    conn: sqlite3.Connection,
    endpoint: str,
    params: dict,
    ttl_hours: int = 24,
) -> list[dict] | None:
    """Cache-first CBBD fetcher; skips network calls if fresh DB rows or quota cap block it."""
    api_key = os.getenv("CBBD_API_KEY")
    if not api_key:
        return None

    params_hash = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    month_key = datetime.now(timezone.utc).strftime("%Y%m")

    recent = conn.execute(
        """
        SELECT fetched_at FROM api_usage_log
        WHERE provider = 'cbbd' AND endpoint = ? AND params_hash = ?
        ORDER BY fetched_at DESC LIMIT 1
        """,
        (endpoint, params_hash),
    ).fetchone()
    if recent:
        age_hours = (
            datetime.now(timezone.utc) - datetime.fromisoformat(recent[0])
        ).total_seconds() / 3600.0
        if age_hours < ttl_hours:
            return None

    if not can_spend_quota(conn, "cbbd", CBBD_MONTHLY_LIMIT, CBBD_RESERVE_BUFFER):
        print("CBBD monthly quota buffer reached; skipping API call.")
        return None

    # Wire real HTTP request here when ready (Bearer CBBD_API_KEY)
    conn.execute(
        """
        INSERT INTO api_usage_log (month_yyyymm, provider, endpoint, params_hash, status_code, fetched_at)
        VALUES (?, 'cbbd', ?, ?, ?, ?)
        """,
        (month_key, endpoint, params_hash, 200, datetime.now(timezone.utc).isoformat()),
    )
    return []


def upsert_profiles(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    migrate_team_profiles(conn)
    now_iso = datetime.now(timezone.utc).isoformat()

    work = df.copy()
    for col in PROFILE_VALUE_COLS:
        if col not in work.columns:
            work[col] = None

    key_cols = ["season", "team", "as_of_date", "source"]
    all_cols = key_cols + PROFILE_VALUE_COLS + ["raw_json", "ingested_at"]
    placeholders = ", ".join(["?"] * len(all_cols))
    col_sql = ", ".join(all_cols)

    records = [
        (
            int(r.season),
            str(r.team),
            str(r.as_of_date),
            str(r.source),
            *[None if pd.isna(getattr(r, c)) else getattr(r, c) for c in PROFILE_VALUE_COLS],
            None,
            now_iso,
        )
        for r in work[key_cols + PROFILE_VALUE_COLS].itertuples(index=False)
    ]
    conn.executemany(
        f"INSERT OR REPLACE INTO team_profiles ({col_sql}) VALUES ({placeholders})",
        records,
    )
    return len(records)


def main() -> None:
    season = 2027  # CBBD uses ending year (2027 = 2026-27 season)
    as_of_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    with sqlite3.connect(DB_PATH) as conn:
        ensure_tables(conn)
        overrides = dict(conn.execute("SELECT odds_name, torvik_name FROM team_overrides").fetchall())

        csv_df = load_csv_candidates(CSV_DROP_DIR, overrides)
        if not csv_df.empty:
            if "season" not in csv_df.columns:
                csv_df["season"] = season
            if "as_of_date" not in csv_df.columns:
                csv_df["as_of_date"] = as_of_date
            written = upsert_profiles(conn, csv_df)
            print(f"Ingested {written} CSV profile rows.")

        _ = fetch_cbbd_if_needed(conn, "/teams", {"season": season}, ttl_hours=168)
        conn.commit()


if __name__ == "__main__":
    main()
