import json, sqlite3
import pandas as pd

raw = pd.DataFrame(json.load(open("data/raw/2027_super_sked.json", encoding="utf-8")))
proj = pd.to_numeric(raw[13], errors="coerce") - pd.to_numeric(raw[19], errors="coerce")
proj.index = raw[0].astype(str)
proj = proj[~proj.index.duplicated()]

conn = sqlite3.connect("data/ncaab.db")
df = pd.read_sql("SELECT game_key, actual_margin FROM games_backtest_d1 ORDER BY game_date, game_key", conn).iloc[250:]
err = df.actual_margin - df.game_key.map(proj)
print("Games:", err.count(), "| Source projection MAE:", round(err.abs().mean(), 3))