from pathlib import Path

p = Path("recompute_edges.py")
src = p.read_text()

# Add a rating-to-points scale factor if not already present
if "RATING_TO_PTS" not in src:
    src = src.replace(
        "SOS_WEIGHT = 0.25",
        "SOS_WEIGHT = 0.25\nRATING_TO_PTS = 0.40  # dampens board net_rating gaps to spread points",
        1,
    )

old_spread = """    # Spread branch: normalize side against away/home canonical names + aliases
    rating_diff_raw = (float(row["home_net"]) - float(row["away_net"])) + HCA_POINTS
    sos_diff = float(row["home_sos_net"]) - float(row["away_sos_net"])
    home_spread_sos = -(rating_diff_raw + SOS_WEIGHT * sos_diff)

    is_home = side_low in ("home", str(row["home_canon"]).lower(), str(row["home_team"]).lower())
    is_away = side_low in ("away", str(row["away_canon"]).lower(), str(row["away_team"]).lower())

    # Align SOS spread to the picked side without flipping model_line's sign convention
    sos_adj_line = home_spread_sos if is_home else -home_spread_sos
    ewma_line = round(EWMA_ALPHA * sos_adj_line + (1.0 - EWMA_ALPHA) * model_line, 2)

    # Normalize market_line to the picked side before computing cover probability
    picked_mkt = mkt if is_home else -mkt
    z = (-ewma_line + picked_mkt) / SPREAD_SIGMA"""

new_spread = """    # Spread branch: convert rating/SOS gap to points on the home-margin scale
    rating_diff_pts = RATING_TO_PTS * (float(row["home_net"]) - float(row["away_net"])) + HCA_POINTS
    sos_diff_pts = RATING_TO_PTS * SOS_WEIGHT * (float(row["home_sos_net"]) - float(row["away_sos_net"]))
    home_spread_sos = -(rating_diff_pts + sos_diff_pts)

    is_home = side_low in ("home", str(row["home_canon"]).lower(), str(row["home_team"]).lower())
    picked_spread_sos = home_spread_sos if is_home else -home_spread_sos

    # Blend with model_line (already on picked-side convention)
    ewma_line = round(EWMA_ALPHA * picked_spread_sos + (1.0 - EWMA_ALPHA) * model_line, 2)

    # Use mkt directly if paper_trades stores market_line on picked-side convention;
    # flip sign only if your market_line is always home-relative on away picks.
    z = (-ewma_line + mkt) / SPREAD_SIGMA
    sos_adj_line = picked_spread_sos"""

assert old_spread in src, "Spread block did not match; check recompute_edges.py manually."
p.write_text(src.replace(old_spread, new_spread, 1))
print("Patched recompute_edges.py")
