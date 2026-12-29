import json
from pathlib import Path
import pandas as pd

rows = json.loads(Path("data/raw/2027_super_sked.json").read_text(encoding="utf-8"))
now = {r[0]: r for r in rows}
snap = Path("data/leak_snapshot.json")
cols = [9, 10, 13, 15, 16, 19, 20]

def played(r):
    try:
        return float(r[27]) > 0 and float(r[28]) > 0
    except (TypeError, ValueError):
        return False

if not snap.exists():
    today = pd.Timestamp.today().normalize()
    soon = {k: r for k, r in now.items()
            if not played(r) and 0 <= (pd.to_datetime(r[1]) - today).days <= 2}
    snap.write_text(json.dumps(soon), encoding="utf-8")
    print("Saved", len(soon), "upcoming games")
else:
    old = json.loads(snap.read_text(encoding="utf-8"))
    done = [k for k in old if k in now and played(now[k])]
    for i in cols:
        changed = sum(str(old[k][i]) != str(now[k][i]) for k in done)
        print(f"[{i}] changed in {changed} of {len(done)} finished games")