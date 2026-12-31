"""Tuned ratings, plus predictions of how spreads and totals will move.

    PYTHONPATH=src python src/26_line_model.py     # held-out results

19_daily_picks.py uses this. Rating settings were chosen on 2024-25 only.
Movement models learn from earlier games and their open and close (same book).
Every input for a game comes from games on earlier days.
"""
import collections
import importlib
import math

import numpy as np
import pandas as pd

bt = importlib.import_module("16_backtest_pit")
pre = importlib.import_module("18_backtest_preseason")
mv = importlib.import_module("21_backtest_line_movement")
try:
    from sklearn.ensemble import HistGradientBoostingRegressor
except ImportError:
    HistGradientBoostingRegressor = None
    print("scikit-learn is not installed: using the simpler model (pip install scikit-learn)")

LUCK = 0.25         # share of 3-point shooting luck removed before rating teams
PENALTY, FIRST_PENALTY, PRIOR_CARRY, HCA_PENALTY, HFA_PENALTY = 6, 2, 1.07, 80, 500
FACTORS = ("efg", "tov", "orb", "ftr", "tpar", "paint")


def ratings(df, prior, lam, half_life=1e9, carry=0.9, hca_pen=None, hfa_pen=2.0):
    """Walk a season day by day, like 16's run_season, with a home edge per team."""
    teams = sorted(set(df.home) | set(df.away))
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    extra = n if hca_pen else 0
    m, k = 2 * n + 2 + extra, n + 1
    b0, p0 = np.zeros(m), np.zeros(k)
    b0[2 * n], b0[2 * n + 1], p0[-1] = 105.0, 1.6, 68.0
    if prior:
        eff, pace, (mean, hfa, pmean), home_edge = prior
        for t, i in ix.items():
            if t in eff:
                b0[i], b0[n + i] = carry * eff[t][0], carry * eff[t][1]
                p0[i] = carry * pace[t]
            if extra and t in home_edge:
                b0[2 * n + 2 + i] = 0.7 * home_edge[t]
        b0[2 * n], b0[2 * n + 1], p0[-1] = mean, hfa, pmean
    pen = np.r_[np.full(2 * n, lam), 2.0, hfa_pen, np.full(extra, hca_pen or 0)]
    ppen = np.r_[np.full(n, lam), 2.0]
    A, a = np.zeros((m, m)), np.zeros(m)
    B, c = np.zeros((k, k)), np.zeros(k)
    preds, last, pending = [], None, []

    def add(g):
        if pd.isna(g.hp):
            return
        h, v = ix[g.home], ix[g.away]
        for off, dfn, sign, pts in ((h, v, g.site, g.hp), (v, h, -g.site, g.ap)):
            cols = [off, n + dfn, 2 * n, 2 * n + 1]
            x = [1.0, 1.0, 1.0, sign]
            if extra:
                cols.append(2 * n + 2 + h)
                x.append(sign)
            cols, x, w = np.array(cols), np.array(x, float), g.poss / 68
            A[np.ix_(cols, cols)] += w * np.outer(x, x)
            a[cols] += w * x * (100 * pts / g.poss)
        cols = np.array([h, v, n])
        B[np.ix_(cols, cols)] += 1
        c[cols] += g.pace

    for day, games in df.groupby("day"):
        if last is not None and half_life < 1e8:
            d = 0.5 ** ((day - last).days / half_life)
            A *= d; a *= d; B *= d; c *= d
        last = day
        for g in pending:
            add(g)
        beta = np.linalg.solve(A + np.diag(pen), a + pen * b0)
        tempo = np.linalg.solve(B + np.diag(ppen), c + ppen * p0)
        for g in games.itertuples():
            h, v = ix[g.home], ix[g.away]
            edge = (beta[2 * n + 1] + (beta[2 * n + 2 + h] if extra else 0)) * g.site
            eh = beta[2 * n] + beta[h] + beta[n + v] + edge
            ea = beta[2 * n] + beta[v] + beta[n + h] - edge
            poss = tempo[-1] + tempo[h] + tempo[v]
            preds.append((g.id, (eh - ea) * poss / 100, (eh + ea) * poss / 100))
        pending = list(games.itertuples())
    for g in pending:
        add(g)
    beta = np.linalg.solve(A + np.diag(pen), a + pen * b0)
    tempo = np.linalg.solve(B + np.diag(ppen), c + ppen * p0)
    end = ({t: (beta[i], beta[n + i]) for t, i in ix.items()},
           {t: tempo[i] for t, i in ix.items()},
           (beta[2 * n], beta[2 * n + 1], tempo[-1]),
           {t: (beta[2 * n + 2 + i] if extra else 0) for t, i in ix.items()})
    return pd.DataFrame(preds, columns=["id", "model", "model_total"]), end


def market_ratings(df, carried, lam=1.0, half_life=30.0):
    """Team strength as the betting market saw it, from earlier closing spreads."""
    teams = sorted(set(df.home) | set(df.away))
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    b0 = np.zeros(n + 1)
    b0[n] = 3.0
    for t, i in ix.items():
        b0[i] = 0.8 * carried.get(t, 0.0)
    pen = np.r_[np.full(n, lam), 1.0]
    A, a = np.zeros((n + 1, n + 1)), np.zeros(n + 1)
    preds, last, count = {}, None, collections.Counter()
    for day, games in df.groupby("day"):
        if last is not None:
            d = 0.5 ** ((day - last).days / half_life)
            A *= d; a *= d
        last = day
        beta = np.linalg.solve(A + np.diag(pen), a + pen * b0)
        for g in games.itertuples():
            h, v = ix[g.home], ix[g.away]
            preds[g.id] = (beta[h] - beta[v] + beta[n] * g.site, min(count[g.home], count[g.away]))
        for g in games.itertuples():
            if pd.isna(g.close) or pd.isna(g.hp):
                continue
            cols = np.array([ix[g.home], ix[g.away], n])
            x = np.array([1.0, -1.0, g.site])
            A[np.ix_(cols, cols)] += np.outer(x, x)
            a[cols] += x * g.close
            count[g.home] += 1
            count[g.away] += 1
    beta = np.linalg.solve(A + np.diag(pen), a + pen * b0)
    return preds, {t: beta[i] for t, i in ix.items()}


def market_totals(df, carried, lam=1.0, half_life=30.0):
    """The total the betting market usually sets for these teams, from earlier closing totals."""
    teams = sorted(set(df.home) | set(df.away))
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    b0 = np.array([0.7 * carried.get(t, 0.0) for t in teams] + [145.0])
    pen = np.r_[np.full(n, lam), 0.05]
    A, a = np.zeros((n + 1, n + 1)), np.zeros(n + 1)
    preds, last = {}, None
    for day, games in df.groupby("day"):
        if last is not None:
            d = 0.5 ** ((day - last).days / half_life)
            A *= d; a *= d
        last = day
        beta = np.linalg.solve(A + np.diag(pen), a + pen * b0)
        for g in games.itertuples():
            preds[g.id] = beta[ix[g.home]] + beta[ix[g.away]] + beta[n]
        for g in games.itertuples():
            closing = g.total if pd.isna(g.t_close) else g.t_close
            if pd.isna(closing) or pd.isna(g.hp):
                continue
            cols = np.array([ix[g.home], ix[g.away], n])
            A[np.ix_(cols, cols)] += 1
            a[cols] += closing
    beta = np.linalg.solve(A + np.diag(pen), a + pen * b0)
    return preds, {t: beta[i] for t, i in ix.items()}


def total_history(d):
    """Recent drift of totals: league-wide, and for the two teams, from earlier days only."""
    d = d.copy()
    done = d[d.hp.notna()]
    closing = done.t_close.fillna(done.total)
    daily = done.assign(move=done.t_close - done.t_open,
                        over=(done.hp + done.ap - closing).clip(-30, 30)).groupby("day")[["move", "over"]]
    sums, counts = daily.sum(), daily.count()
    league = {}
    for day in d.day.unique():
        for name, window in (("move", 5), ("over", 10)):
            keep = [day - pd.Timedelta(days=window).to_pytimedelta() <= x < day for x in sums.index]
            league[day, name] = sums[name][keep].sum() / (counts[name][keep].sum() + 40)
    d["x_drift"] = [league[x, "move"] for x in d.day]
    d["x_overs"] = [league[x, "over"] for x in d.day]
    over, move, rows = collections.defaultdict(list), collections.defaultdict(list), {}
    mean = lambda values, n, pad: sum(values[-n:]) / (len(values[-n:]) + pad)
    for _, games in d.groupby("day"):
        for g in games.itertuples():
            rows[g.id] = [mean(x[g.home], n, pad) + mean(x[g.away], n, pad)
                          for x in (over, move) for n, pad in ((1, 1), (99, 6))]
        for g in games.itertuples():
            if pd.isna(g.hp) or pd.isna(g.t_close):
                continue
            for team in (g.home, g.away):
                over[team].append(float(np.clip(g.hp + g.ap - g.t_close, -25, 25)))
                move[team].append(g.t_close - g.t_open)
    for i, name in enumerate(("x_over1", "x_over_all", "x_tmove1", "x_tmove_all")):
        d[name] = [rows[x][i] for x in d.id]
    d["x_favorite"] = d.opening.abs().fillna(d.close.abs()).fillna(d.model.abs())
    d["x_games"] = d.groupby("day").id.transform("size")
    return d


def box_scores(season):
    return {(r["gameId"], bool(r["isHome"])): r.get("teamStats") or {}
            for r in bt.load(season, "games_teams")}


def factor(stats, name):
    four = stats.get("fourFactors") or {}
    if name in ("efg", "tov", "orb", "ftr"):
        return four.get({"efg": "effectiveFieldGoalPct", "tov": "turnoverRatio",
                         "orb": "offensiveReboundPct", "ftr": "freeThrowRate"}[name])
    if name == "paint":
        return (stats.get("points") or {}).get("inPaint")
    three = (stats.get("threePointFieldGoals") or {}).get("attempted")
    all_shots = (stats.get("fieldGoals") or {}).get("attempted")
    return 100 * three / all_shots if three is not None and all_shots else None


def three_average(box):
    shots = [s.get("threePointFieldGoals") or {} for s in box.values()]
    return sum(s.get("made") or 0 for s in shots) / sum(s.get("attempted") or 0 for s in shots)


def without_luck(df, box, average):
    """Scores with part of each team's hot or cold 3-point shooting taken out."""
    df = df.copy()
    for col, home in (("hp", True), ("ap", False)):
        points = np.array(df[col], dtype=float)
        for i, game in enumerate(df.id):
            shots = box.get((game, home), {}).get("threePointFieldGoals") or {}
            if shots.get("attempted"):
                points[i] -= 3 * LUCK * ((shots.get("made") or 0) - average * shots["attempted"])
        df[col] = points
    return df


def total_lines(season):
    out = {}
    for r in bt.load(season, "lines"):
        quoted = {x["provider"]: x for x in r.get("lines") or []}
        for book in mv.BOOKS:
            x = quoted.get(book, {})
            opening, closing = x.get("overUnderOpen"), x.get("overUnder")
            if opening and closing and 90 < opening < 200 and abs(closing - opening) <= 15:
                out[r["gameId"]] = (opening, closing)
                break
    return out


def build(season_now=2027, upcoming=None, cutoff=None, first_out=2026):
    """Feature tables for 2026 and season_now (with upcoming games added)."""
    seasons = (2025, 2026, season_now)
    frames = {s: bt.season_frame(s) for s in (2024, *seasons)}
    if cutoff is not None:  # only games that had started by then
        started = {g["id"] for g in bt.load(season_now, "games")
                   if pd.Timestamp(g["startDate"]) < cutoff}
        frames[season_now] = frames[season_now][frames[season_now].id.isin(started)]
    boxes = {s: box_scores(s) for s in frames}
    games = {s: {g["id"]: g for g in bt.load(s, "games")} for s in (2024, *seasons)}
    if upcoming is not None and len(upcoming):
        ahead = upcoming.assign(hp=np.nan, ap=np.nan, poss=np.nan, pace=np.nan, close=np.nan,
                                total_open=upcoming.total)
        keep = frames[season_now][~frames[season_now].id.isin(ahead.id)]
        frames[season_now] = pd.concat([keep, ahead[keep.columns]]).sort_values(["day", "id"])
    averages = {s: three_average(b) for s, b in boxes.items() if s < season_now}
    averages[season_now] = three_average(boxes[season_now])

    def scoring(half_life=1e9, lam=PENALTY, first=FIRST_PENALTY, carry=PRIOR_CARRY,
                hca=HCA_PENALTY, hfa=HFA_PENALTY, luck=True):
        used = {s: without_luck(f, boxes[s], averages[max(s - 1, 2024)]) if luck else f
                for s, f in frames.items()}
        kw = dict(half_life=half_life, hca_pen=hca, hfa_pen=hfa)
        _, end24 = ratings(used[2024], None, first, **kw)
        _, end25 = ratings(used[2025], end24, first, **kw)
        coefs = pre.fit(end24[:3], end25[:3], pre.features(2025))
        end, out = end24, {}
        for s in seasons:
            eff, pace, mean = pre.roster_prior(end[:3], pre.features(s), coefs)
            out[s], end = ratings(used[s], (eff, pace, mean, end[3]), lam, carry=carry, **kw)
        return {s: p.set_index("id") for s, p in out.items()}

    main = scoring()
    recent = scoring(half_life=90, lam=8, first=4, carry=1.0, hca=None, hfa=2.0, luck=False)
    # each box-score factor, rated the same way as scoring
    by_factor = {}
    for name in FACTORS:
        end = None
        for s in (2024, *seasons):
            df = frames[s].copy()
            values = {home: np.array([factor(boxes[s].get((g, home), {}), name) for g in df.id],
                                     dtype=float) for home in (True, False)}
            typical = np.nanmedian(np.r_[values[True], values[False]]) if end is None else end[2][0]
            for col, home in (("hp", True), ("ap", False)):
                v = np.where(np.isnan(values[home]), typical, values[home])
                df[col] = v * df.poss / 100  # stays blank for games not played
            prior = (end[0], end[1], (typical, 0.0, end[2][2]), end[3]) if end else None
            preds, end = ratings(df, prior, 8, carry=0.7)
            if s in seasons:
                by_factor[s, name] = preds.set_index("id")

    carried, usual, out = {}, {}, {}
    for s in seasons:
        market, carried = market_ratings(frames[s], carried)
        quoted = total_lines(s)
        lined = frames[s].assign(t_close=[quoted.get(g, (np.nan, np.nan))[1] for g in frames[s].id])
        market_total, usual = market_totals(lined, usual)
        if s < first_out:
            continue
        out[s] = features(s, frames[s], games, boxes[s], averages[s - 1], main[s], recent[s],
                          {n: by_factor[s, n] for n in FACTORS}, market)
        out[s]["x_mkt_total"] = out[s].id.map(market_total)
        out[s] = total_history(out[s])
    return out


def features(season, frame, games, box, average3, main, recent, by_factor, market):
    d = frame.join(main, on="id")
    spreads, totals = mv.same_book_lines(season), total_lines(season)
    states = collections.defaultdict(collections.Counter)
    for g in games[season - 1].values():
        if not g["neutralSite"]:
            states[g["homeTeamId"]][g.get("state")] += 1
    hist = collections.defaultdict(lambda: collections.defaultdict(list))
    conf, elo, rows = collections.defaultdict(list), {}, {}
    mean = lambda h, k, n, pad: sum(h[k][-n:]) / (len(h[k][-n:]) + pad) if h[k] else 0.0
    for day, today in d.groupby("day"):
        for g in today.itertuples():
            meta = games[season][g.id]
            sides = []
            for team, league, where in ((g.home, meta["homeConference"], "home_res"),
                                        (g.away, meta["awayConference"], "road_res")):
                h = hist[team]
                rest = min((day - h["day"][-1]).days, 10) if h["day"] else 10
                state = states[team].most_common(1)
                sides.append(dict(
                    rest=rest, b2b=float(rest <= 1), played=len(h["day"]),
                    form=mean(h, "res", 5, 2), last=h["res"][-1] if h["res"] else 0.0,
                    season_res=mean(h, "res", 99, 4), site_res=mean(h, where, 99, 6),
                    lastm=h["margin"][-1] if h["margin"] else 0.0,
                    luck3=mean(h, "luck3", 99, 3), oluck3=mean(h, "oluck3", 99, 3),
                    conf=sum(conf[league]) / (len(conf[league]) + 20) if conf[league] else 0.0,
                    instate=float(bool(state) and state[0][0] == meta.get("state")),
                    ats1=mean(h, "ats", 1, 2), ats5=mean(h, "ats", 5, 2),
                    pmove=mean(h, "move", 5, 2), tres=mean(h, "tres", 5, 2), tmove=mean(h, "tmove", 5, 2)))
            home, away = sides
            f = {k: home[k] - away[k] for k in home}
            f["tres"], f["tmove"] = home["tres"] + away["tres"], home["tmove"] + away["tmove"]
            f["away_instate"] = away["instate"]
            f["min_played"] = min(home["played"], away["played"])
            eh, ea = elo.get(g.home, meta.get("homeTeamEloStart")), elo.get(g.away, meta.get("awayTeamEloStart"))
            f["elo_gap"] = (eh - ea) / 25 + 3.0 * g.site - g.model if eh and ea else 0.0
            f["recency_gap"] = recent.model[g.id] - g.model
            f["mkt"], f["mkt_n"] = market[g.id]
            for name, p in by_factor.items():
                f[f"ff_{name}"], f[f"ffs_{name}"] = p.model[g.id], p.model_total[g.id]
            f["model"], f["model_total"] = g.model, g.model_total
            f["early"] = float(f["min_played"] < 5)
            f["model_early"] = g.model * f["early"]
            f["big"] = np.sign(g.model) * max(abs(g.model) - 12, 0)
            f["site"], f["neutral"] = g.site, float(g.site == 0)
            f["confgame"] = float(bool(meta["conferenceGame"]))
            f["model_conf"], f["site_conf"] = g.model * f["confgame"], g.site * f["confgame"]
            f["month"] = (day.month - 11) % 12
            rows[g.id] = f
        for g in today.itertuples():  # results become history only after the day
            if pd.isna(g.hp):
                continue
            meta = games[season][g.id]
            res = float(np.clip(g.hp - g.ap - g.model, -20, 20))
            for home, team, sign in ((True, g.home, 1), (False, g.away, -1)):
                h = hist[team]
                h["day"].append(day)
                h["res"].append(sign * res)
                h["margin"].append(sign * (g.hp - g.ap))
                if g.site:
                    h["home_res" if home else "road_res"].append(sign * res)
                for key, side in (("luck3", home), ("oluck3", not home)):
                    shots = box.get((g.id, side), {}).get("threePointFieldGoals") or {}
                    if shots.get("attempted"):
                        h[key].append(3 * ((shots.get("made") or 0) - average3 * shots["attempted"]))
                if not pd.isna(g.close):
                    h["ats"].append(sign * float(np.clip(g.hp - g.ap - g.close, -20, 20)))
                if g.id in spreads:
                    h["move"].append(sign * (spreads[g.id][1] - spreads[g.id][0]))
                if g.id in totals:
                    opening, closing = totals[g.id]
                    h["tres"].append(float(np.clip(g.hp + g.ap - closing, -25, 25)))
                    h["tmove"].append(closing - opening)
                end = meta.get("homeTeamEloEnd" if home else "awayTeamEloEnd")
                if end:
                    elo[team] = end
            if not meta["conferenceGame"]:
                conf[meta["homeConference"]].append(res)
                conf[meta["awayConference"]].append(-res)
    d = d.join(pd.DataFrame.from_dict(rows, orient="index").add_prefix("x_"), on="id")
    for col, source, i in (("opening", spreads, 0), ("closing", spreads, 1),
                           ("t_open", totals, 0), ("t_close", totals, 1)):
        d[col] = [source.get(g, (np.nan, np.nan))[i] for g in d.id]
    return d


SPREAD_COLS = ["x_" + c for c in (
    "gap gapc gape ref site pmove ats1 ats5 mgap mgapc mgape mkt_n elo_gap recency_gap rest b2b "
    "away_instate instate played form last season_res site_res lastm luck3 oluck3 conf model "
    "model_early big model_conf site_conf neutral").split()] + [f"x_ff_{n}" for n in FACTORS] + [
    f"x_ffs_{n}" for n in FACTORS]
TOTAL_COLS = ["x_" + c for c in (
    "tgap tgapc tref tres tmove slate model_total early neutral confgame month rest b2b mkt_total "
    "mtgap mtgapc mtslate drift overs over1 over_all tmove1 tmove_all favorite games").split()] + [
    f"x_ffs_{n}" for n in FACTORS]


def with_reference(d, spread_ref, total_ref):
    """Add the inputs that compare our numbers with the line we would bet."""
    d = d.copy()
    d["x_ref"] = d[spread_ref]
    d["x_gap"] = d.model - d[spread_ref]
    d["x_gapc"] = np.clip(d.x_gap, -3, 3)
    d["x_gape"] = d.x_gap * d.x_early
    d["x_mgap"] = d.x_mkt - d[spread_ref]
    d["x_mgapc"] = np.clip(d.x_mgap, -3, 3)
    d["x_mgape"] = d.x_mgap * (d.x_mkt_n < 4)
    d["x_tref"] = d[total_ref]
    d["x_tgap"] = d.model_total - d[total_ref]
    d["x_tgapc"] = np.clip(d.x_tgap, -4, 4)
    d["x_slate"] = d.groupby("day").x_tgap.transform("mean")
    d["x_mtgap"] = d.x_mkt_total - d[total_ref]
    d["x_mtgapc"] = np.clip(d.x_mtgap, -4, 4)
    d["x_mtslate"] = d.groupby("day").x_mtgap.transform("mean")
    return d


def movement(train, test, cols, move):
    """Predicted line move: the average of a linear model and boosted trees."""
    X, T = train[cols].to_numpy(float), test[cols].to_numpy(float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    X = np.c_[np.ones(len(X)), (X - mu) / sd]
    T = np.c_[np.ones(len(T)), (T - mu) / sd]
    y = np.clip(move, -8, 8)
    pen = np.eye(X.shape[1]) * 30
    pen[0, 0] = 0
    linear = T @ np.linalg.solve(X.T @ X + pen, X.T @ y)
    if HistGradientBoostingRegressor is None:
        return linear
    trees = HistGradientBoostingRegressor(
        loss="absolute_error", max_depth=3, learning_rate=0.02, max_iter=300,
        min_samples_leaf=150, random_state=0).fit(train[cols], y)
    return (linear + trees.predict(test[cols])) / 2


def predict(upcoming, cutoff, season_now=2027):
    """model, model_total and predicted moves for upcoming games.

    upcoming needs the columns of season_frame plus line (home margin) and total.
    """
    data = build(season_now, upcoming, cutoff)
    past = pd.concat([data[2026], data[season_now][data[season_now].hp.notna()]])
    ahead = data[season_now]
    ahead = ahead[ahead.id.isin(upcoming.id)].merge(upcoming[["id", "line"]], on="id")
    out = ahead[["id", "model", "model_total", "x_mkt"]].rename(columns={"x_mkt": "market_rating"})
    for name, was, close, cols, now in (
            ("predicted_move", "opening", "closing", SPREAD_COLS, "line"),
            ("predicted_total_move", "t_open", "t_close", TOTAL_COLS, "total")):
        train = with_reference(past.dropna(subset=[was, close]), was, was)
        test = with_reference(ahead.dropna(subset=[now]), now, now)
        moves = (train[close] - train[was]).to_numpy()
        out[name] = (out.id.map(dict(zip(test.id, movement(train, test, cols, moves))))
                     if len(test) else np.nan)
    return out


def record(pred, move, result, levels):
    text = ""
    for t in levels:
        k = np.abs(pred) >= t
        side = np.sign(pred[k])
        clv, res = side * move[k], side * result[k]
        w, l = (res > 0).sum(), (res < 0).sum()
        if w + l:
            text += (f"\n   predicted move>={t}: n={k.sum():4d}  CLV {clv.mean():+.2f} "
                     f"+/- {1.96 * clv.std() / math.sqrt(len(clv)):.2f}  at open {w}-{l} = {w / (w + l):.1%}")
    return text


def main():
    data = build()
    for s in (2026, 2027):
        d = data[s][data[s].hp.notna()]
        print(f"{s}: average miss, margin {(d.hp - d.ap - d.model).abs().mean():.3f}, "
              f"total {(d.hp + d.ap - d.model_total).abs().mean():.3f} ({len(d)} games)")
    for label, opening, closing, cols, levels, actual in (
            ("SPREAD", "opening", "closing", SPREAD_COLS, (0.75, 1.0), lambda d: d.hp - d.ap),
            ("TOTAL", "t_open", "t_close", TOTAL_COLS, (1.0, 1.5, 2.0), lambda d: d.hp + d.ap)):
        train, test = (with_reference(data[s].dropna(subset=["hp", opening, closing]), opening, opening)
                       for s in (2026, 2027))
        pred = movement(train, test, cols, (train[closing] - train[opening]).to_numpy())
        print(f"\n{label}: fitted on 2025-26, tested on 2026-27" + record(
            pred, (test[closing] - test[opening]).to_numpy(), (actual(test) - test[opening]).to_numpy(), levels))


if __name__ == "__main__":
    main()
