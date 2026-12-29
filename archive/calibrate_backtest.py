import math
import sqlite3
import numpy as np
import pandas as pd

DB_PATH = "data/ncaab.db"
AS_OF_DATE = "2026-12-25"

with sqlite3.connect(DB_PATH) as conn:
    games = pd.read_sql_query("""
        SELECT
            game_key, game_date, context,
            team1, team2,
            t1_oe, t1_de, t1_tempo,
            t2_oe, t2_de, t2_tempo,
            pts1, pts2,
            pred_pts1, pred_pts2,
            pred_margin, actual_margin,
            pred_total, actual_total
        FROM games_backtest_d1
        WHERE actual_margin IS NOT NULL
          AND pred_margin IS NOT NULL
          AND actual_total IS NOT NULL
          AND pred_total IS NOT NULL
    """, conn)

    sos = pd.read_sql_query("""
        SELECT team_canon, net_rating, sos_net, sos_off, sos_def
        FROM sos_board_rankings
        WHERE as_of_date = ?
    """, conn, params=(AS_OF_DATE,))

margin_err = games["actual_margin"] - games["pred_margin"]
total_err = games["actual_total"] - games["pred_total"]

spread_rmse = float(np.sqrt(np.mean(margin_err ** 2)))
spread_mae = float(np.mean(np.abs(margin_err)))
spread_mad_sigma = float(1.4826 * np.median(np.abs(margin_err - np.median(margin_err))))

total_rmse = float(np.sqrt(np.mean(total_err ** 2)))
total_mae = float(np.mean(np.abs(total_err)))
total_mad_sigma = float(1.4826 * np.median(np.abs(total_err - np.median(total_err))))

print(f"Games evaluated: {len(games)}")
print(f"Margin bias (actual - pred): {margin_err.mean():+.2f} | MAE: {spread_mae:.2f} | RMSE: {spread_rmse:.2f} | MAD-sigma: {spread_mad_sigma:.2f}")
print(f"Total  bias (actual - pred): {total_err.mean():+.2f} | MAE: {total_mae:.2f} | RMSE: {total_rmse:.2f} | MAD-sigma: {total_mad_sigma:.2f}")

# Optional SOS_WEIGHT sweep on team1/team2 games that join to sos_board_rankings
sos_map = sos.set_index("team_canon")["sos_net"].to_dict()
g_sos = games.copy()
g_sos["t1_sos"] = g_sos["team1"].map(sos_map)
g_sos["t2_sos"] = g_sos["team2"].map(sos_map)
g_sos = g_sos.dropna(subset=["t1_sos", "t2_sos"])

if not g_sos.empty:
    sos_diff = g_sos["t1_sos"] - g_sos["t2_sos"]
    print(f"\nSOS-matched backtest rows: {len(g_sos)}")
    results = []
    for w in np.linspace(-0.5, 1.0, 31):
        adj_margin = g_sos["pred_margin"] + w * sos_diff
        rmse = float(np.sqrt(np.mean((g_sos["actual_margin"] - adj_margin) ** 2)))
        mae = float(np.mean(np.abs(g_sos["actual_margin"] - adj_margin)))
        results.append((rmse, mae, round(float(w), 2)))
    results.sort()
    print("Top 5 SOS_WEIGHT values by RMSE:")
    for rmse, mae, w in results[:5]:
        print(f"  SOS_WEIGHT={w:+.2f} -> RMSE={rmse:.3f}, MAE={mae:.3f}")
else:
    print("\nNo team1/team2 matches in sos_board_rankings (check team naming/aliases if needed).")
