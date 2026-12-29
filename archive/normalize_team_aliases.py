import sqlite3
from pathlib import Path

DB_PATH = Path("data/ncaab.db")

ALIASES = {
    "NC State": "N.C. State",
    "N.C. State": "N.C. State",
    "Miami": "Miami FL",
    "Miami FL": "Miami FL",
    "Florida State": "Florida St.",
    "Florida St.": "Florida St.",
}


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS team_aliases (
                raw_name TEXT PRIMARY KEY,
                canon_name TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO team_aliases (raw_name, canon_name)
            VALUES (?, ?)
            """,
            list(ALIASES.items()),
        )

        # Normalize staging/profile tables if present (safe no-op if absent)
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        if "team_profiles_stage" in tables:
            for raw, canon in ALIASES.items():
                conn.execute(
                    """
                    UPDATE team_profiles_stage
                    SET team_canon = ?
                    WHERE team_canon = ? OR team_raw = ?
                    """,
                    (canon, raw, raw),
                )

        # Normalize shadow_signals canonical team columns
        if "shadow_signals" in tables:
            for raw, canon in ALIASES.items():
                conn.execute(
                    "UPDATE shadow_signals SET away_canon = ? WHERE away_canon = ?",
                    (canon, raw),
                )
                conn.execute(
                    "UPDATE shadow_signals SET home_canon = ? WHERE home_canon = ?",
                    (canon, raw),
                )
                conn.execute(
                    "UPDATE shadow_signals SET side = ? WHERE side = ? AND market = 'spreads'",
                    (canon, raw),
                )

        # Clean deduplicated view over v_team_profiles_latest
        conn.execute("DROP VIEW IF EXISTS v_team_profiles_canon")
        conn.execute(
            """
            CREATE VIEW v_team_profiles_canon AS
            WITH mapped AS (
                SELECT
                    p.*,
                    COALESCE(a.canon_name, p.team) AS team_canon,
                    ROW_NUMBER() OVER (
                        PARTITION BY p.season, COALESCE(a.canon_name, p.team), p.as_of_date
                        ORDER BY
                            CASE WHEN p.source = 'csv:download.csv' THEN 0 ELSE 1 END,
                            p.ingested_at DESC,
                            p.source DESC
                    ) AS rn
                FROM v_team_profiles_latest p
                LEFT JOIN team_aliases a
                    ON p.team = a.raw_name
            )
            SELECT
                season,
                team_canon,
                team AS team_raw,
                as_of_date,
                source,
                efg_pct,
                to_rate,
                orb_rate,
                ftr,
                three_pa_rate,
                sos_rating,
                off_rating,
                def_rating,
                tempo,
                opp_efg_pct,
                opp_to_rate,
                opp_orb_rate,
                opp_ftr,
                ingested_at
            FROM mapped
            WHERE rn = 1
            """
        )
        conn.commit()

    print("Normalized team_aliases, shadow_signals, and created v_team_profiles_canon.")


if __name__ == "__main__":
    main()
