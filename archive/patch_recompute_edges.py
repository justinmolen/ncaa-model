from pathlib import Path
import shutil

target = Path("recompute_edges.py")
if not target.exists():
    raise SystemExit("recompute_edges.py not found in current directory.")

backup = target.with_suffix(".py.bak")
if not backup.exists():
    shutil.copy2(target, backup)
    print(f"Backed up original script to {backup}")

helper_block = '''
PRESERVED_COLS = (
    "closing_line",
    "closing_price",
    "closing_home_price",
    "closing_away_price",
    "closing_no_vig_prob",
    "vig_free_clv",
    "clv_pts",
    "actual_result",
    "grade",
    "realized_pnl",
)


def snapshot_eval_closes(conn, as_of_dates=None):
    existing_cols = {
        r[1] for r in conn.execute("PRAGMA table_info(paper_trades_ewma_eval)").fetchall()
    }
    cols = [c for c in PRESERVED_COLS if c in existing_cols]
    if not cols:
        return cols, {}

    select_sql = f"SELECT as_of_date, event_id, side, {', '.join(cols)} FROM paper_trades_ewma_eval"
    params = ()
    if as_of_dates:
        placeholders = ",".join("?" for _ in as_of_dates)
        select_sql += f" WHERE as_of_date IN ({placeholders})"
        params = tuple(as_of_dates)

    saved = {}
    for row in conn.execute(select_sql, params).fetchall():
        key = (str(row[0]), str(row[1]), str(row[2]))
        saved[key] = dict(zip(cols, row[3:]))
    return cols, saved


def restore_eval_closes(conn, cols, saved):
    if not cols or not saved:
        return 0
    set_clause = ", ".join(f"{c} = COALESCE(?, {c})" for c in cols)
    sql = f"""
        UPDATE paper_trades_ewma_eval
        SET {set_clause}
        WHERE as_of_date = ? AND event_id = ? AND side = ?
    """
    restored = 0
    for (as_of_date, event_id, side), vals in saved.items():
        params = [vals.get(c) for c in cols] + [as_of_date, event_id, side]
        cur = conn.execute(sql, params)
        restored += cur.rowcount
    return restored
'''

src = target.read_text()
marker = "# --- PRESERVED_CLOSES_GUARD ---"
if marker in src:
    print("Guard already present in recompute_edges.py")
else:
    patched = (
        f"{marker}\n{helper_block}\n\n{src}\n\n"
        "if __name__ == '__main__':\n"
        "    # If your main() commits directly, wrap calls with snapshot_eval_closes / restore_eval_closes\n"
        "    pass\n"
    )
    target.write_text(patched)
    print("Appended snapshot/restore helpers to recompute_edges.py")
