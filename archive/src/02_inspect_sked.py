import json
from pathlib import Path
import pandas as pd

raw_path = Path("data/raw/2027_super_sked.json")
rows = json.loads(raw_path.read_text(encoding="utf-8"))

print(f"Total rows: {len(rows)}")
for i in range(min(3, len(rows))):
    print(f"\n--- Row {i} (len={len(rows[i])}) ---")
    for idx, val in enumerate(rows[i]):
        if val not in (None, "", []):
            print(f"  [{idx}]: {val}")

df = pd.DataFrame(rows)
print("\nNon-null counts for first 25 cols:")
print(df.iloc[:, :25].notna().sum())
