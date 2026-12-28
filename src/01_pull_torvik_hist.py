from pathlib import Path
import pandas as pd
import requests

URL = "https://barttorvik.com/2027_super_sked.json"
RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

resp = requests.get(URL, timeout=30)
resp.raise_for_status()

raw_path = RAW_DIR / "2027_super_sked.json"
raw_path.write_bytes(resp.content)

df = pd.read_json(raw_path)
print(f"Downloaded {len(df)} rows.")
print("Columns:", list(df.columns))
