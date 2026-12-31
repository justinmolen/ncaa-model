"""How much our spread changes when players are out. No API calls.

    python src/32_whos_out.py                         # show everyone listed
    python src/32_whos_out.py ask                     # type in a team and player
    python src/32_whos_out.py players "UL Monroe"     # who is on the team
    python src/32_whos_out.py add "UL Monroe" McPherson
    python src/32_whos_out.py remove "UL Monroe" McPherson
    python src/32_whos_out.py clear

Player box scores come from 23_pull_players.py. The list is data/injuries.csv,
which you keep up to date: take a player off once he is back.

Totals are not adjusted: in past games no version of this improved our totals.
"""
import collections
import gzip
import html
import importlib
import json
import sys

import numpy as np
import pandas as pd

shop = importlib.import_module("22_line_shop")
picks = shop.picks
FILE = shop.INJURIES
PRIOR_MINUTES = 200
# fitted on 2025-26 and 2026-27 results: margin points per point of lineup game score per 40
BETA = 2.59


def box_scores(season):
    rows = {}
    for f in (picks.bt.RAW / str(season)).glob("games_players_*.json.gz"):
        for r in json.loads(gzip.decompress(f.read_bytes())):
            rows[r["gameId"], r["teamId"]] = r
    return sorted(rows.values(), key=lambda r: r["startDate"])


class Players:
    def __init__(self, now):
        season = picks.SEASON
        self.prior = collections.defaultdict(lambda: np.zeros(3))  # minutes, game score, points
        self.current = collections.defaultdict(lambda: np.zeros(3))
        self.games = collections.defaultdict(list)  # team key -> [{athlete: minutes}]
        self.names, self.played, self.latest = {}, collections.Counter(), None
        for r in box_scores(season - 1):
            for p in r["players"]:
                self.prior[p["athleteId"]] += self.line(p)
        total = sum(self.prior.values(), np.zeros(3))
        base = total[1:] / total[0] if total[0] else np.array([0.2, 0.36])
        self.unknown = base * np.array([0.75, 0.85])  # a player we know nothing about
        for r in box_scores(season):
            if pd.Timestamp(r["startDate"]) >= now or not sum(self.line(p)[0] for p in r["players"]):
                continue
            team = picks.team_key(r["team"])
            self.games[team].append({p["athleteId"]: p.get("minutes") or 0 for p in r["players"]})
            self.latest = max(self.latest or r["startDate"], r["startDate"])
            for p in r["players"]:
                self.current[p["athleteId"]] += self.line(p)
                self.names[team, p["athleteId"]] = p["name"]
                self.played[p["athleteId"]] += bool(p.get("minutes"))

    @staticmethod
    def line(p):
        return np.array([p.get("minutes") or 0, p.get("gameScore") or 0, p.get("points") or 0], float)

    def value(self, athlete):
        """(game score, points) per minute, leaning on last season until there is enough of this one."""
        old = self.prior.get(athlete)
        start = (self.unknown if old is None or old[0] <= 0
                 else (old[1:] + PRIOR_MINUTES * self.unknown) / (old[0] + PRIOR_MINUTES))
        now = self.current.get(athlete, np.zeros(3))
        return (now[1:] + PRIOR_MINUTES * start) / (now[0] + PRIOR_MINUTES)

    def rotation(self, team):
        """athlete ids, expected minutes (recent games count more), per-minute values."""
        past = self.games[team]
        ids = sorted(set().union(*past)) if past else []
        if not ids:
            return [], np.zeros(0), np.zeros((0, 2))
        minutes = np.array([[g.get(a, 0) for a in ids] for g in past], float)
        minutes *= (200 / np.maximum(minutes.sum(1), 1))[:, None]
        weight = 0.7 ** np.arange(len(past))[::-1]
        return ids, weight @ minutes / weight.sum(), np.array([self.value(a) for a in ids])

    def lineup(self, minutes, values):
        minutes = np.minimum(minutes, 40)
        for _ in range(3):  # the others share the missing minutes
            minutes = np.minimum(minutes * 200 / max(minutes.sum(), 1), 38)
        return (minutes @ values + max(200 - minutes.sum(), 0) * self.unknown) / 200

    def effect(self, team, out):
        """Change in (game score, points) per 40 minutes without the athletes in `out`."""
        ids, minutes, values = self.rotation(team)
        if not ids or not out:
            return np.zeros(2)
        kept = np.where(np.isin(ids, list(out)), 0, minutes)
        return (self.lineup(kept, values) - self.lineup(minutes, values)) * 40

    def find(self, team, text):
        """Athlete ids on the team whose name contains the text."""
        return [a for (t, a), name in self.names.items()
                if t == team and text.strip().lower() in name.lower()]

    def roster(self, team):
        ids, minutes, _ = self.rotation(team)
        out = []
        for a, expected in sorted(zip(ids, minutes), key=lambda x: -x[1]):
            games = max(self.played[a], 1)
            out.append((self.names[team, a], expected, self.current[a][2] / games,
                        self.games[team][-1].get(a, 0) > 0))
        return out


def read():
    if not FILE.exists():
        return pd.DataFrame(columns=["team", "player"])
    return pd.read_csv(FILE, skipinitialspace=True).dropna(subset=["team", "player"])


def write(rows):
    FILE.parent.mkdir(exist_ok=True)
    rows.to_csv(FILE, index=False)


def add(team, player, players):
    key = picks.team_key(team)
    if key not in players.games:
        return f"No player data for a team called '{team}'. Use the name as the board shows it."
    found = players.find(key, player)
    if len(found) != 1:
        names = ", ".join(players.names[key, a] for a in found) or "nobody"
        return f"'{player}' matches {names}. Type more of the name."
    name = players.names[key, found[0]]
    rows = read()
    rows = rows[~((rows.team.map(picks.team_key) == key) & (rows.player.str.lower() == name.lower()))]
    write(pd.concat([rows, pd.DataFrame([dict(team=team, player=name)])], ignore_index=True))
    return f"Added {name} ({team})."


def listed(players):
    """team key -> [(name, athlete id)], plus entries that did not match."""
    found, missed = collections.defaultdict(list), []
    for r in read().itertuples():
        key = picks.team_key(r.team)
        hits = players.find(key, r.player)
        if len(hits) == 1:
            found[key].append((players.names[key, hits[0]], hits[0]))
        else:
            missed.append(f"{r.player} ({r.team})")
    return found, missed


def impact(board, players):
    """One row per upcoming game that involves a listed player."""
    found, missed = listed(players)
    rows = []
    if not len(board):
        return rows, missed
    for g in board.sort_values("tip").itertuples():
        home, away = picks.team_key(g.home), picks.team_key(g.away)
        if home not in found and away not in found:
            continue
        h = players.effect(home, {a for _, a in found.get(home, [])})
        a = players.effect(away, {a for _, a in found.get(away, [])})
        margin = float(BETA * (h[0] - a[0]))
        lost = sum(players.current[i][2] / max(players.played[i], 1)
                   for t in (home, away) for _, i in found.get(t, []))
        rows.append(dict(when=g.when, game=g.game, home=g.home,
                         out=", ".join(n for t in (away, home) for n, _ in found.get(t, [])),
                         line=g.line, model=g.model, adjusted=g.model + margin,
                         total=g.total, model_total=g.model_total, lost=lost))
    return rows, missed


HEAD = ["Time", "Game", "Out", "Their points a game", "Market spread", "Our spread", "Without them",
        "Market total", "Our total"]


def cells(r):
    spread = lambda v: f"{r['home']} {-v:+.1f}"
    return [r["when"], r["game"], r["out"], f"{r['lost']:.1f}", spread(r["line"]), spread(r["model"]),
            spread(r["adjusted"]), f"{r['total']:g}", f"{r['model_total']:.1f}"]


def note(players, now):
    if players.latest is None:
        return "No player box scores downloaded yet."
    age = (now - pd.Timestamp(players.latest)).days
    stale = f" That is {age} days old: run 23_pull_players.py." if age > 9 else ""
    return f"Player stats run through {pd.Timestamp(players.latest):%b %-d}.{stale}"


def section_html(board, now):
    head = "<h2>Who's out</h2>"
    if not len(read()):
        return head + "<p class=text>Nobody is listed. Use 32_whos_out.py to add a player before you bet.</p>"
    players = Players(now)
    rows, missed = impact(board, players)
    everyone = ", ".join(f"{r.player} ({r.team})" for r in read().itertuples())
    out = head + (f"<p class=text>Listed: {html.escape(everyone)}. Take players off once they are back. "
                  "'Without them' is a rough estimate of our spread and does not change the picks above. "
                  "In past games it lowered the model's average miss only slightly. Totals are not "
                  "adjusted because no version helped; our total does not know these players are out. "
                  f"{note(players, now)}</p>")
    if missed:
        out += f"<p>No match for: {html.escape(', '.join(missed))}.</p>"
    if not rows:
        return out + "<p>No upcoming game on the board has a listed player.</p>"
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in cells(r)) + "</tr>"
                   for r in rows)
    return out + ("<div class=scroll><table><tr>" + "".join(f"<th>{h}</th>" for h in HEAD)
                  + f"</tr>{body}</table></div>")


def show(now):
    players = Players(now)
    print(note(players, now))
    if not len(read()):
        print("Nobody is listed.")
        return
    board = importlib.import_module("29_board").board(now)
    rows, missed = impact(board, players)
    for r in rows:
        v = cells(r)
        print(f"\n{v[0]}  {v[1]}  (out: {v[2]})")
        print(f"  spread: market {v[4]}, ours {v[5]}, without them {v[6]}")
        print(f"  total:  market {v[7]}, ours {v[8]} (not adjusted; they average {v[3]} pts a game)")
    if not rows:
        print("No upcoming game with a line has a listed player.")
    if missed:
        print("No match for:", ", ".join(missed))


def roster_text(players, team):
    rows = players.roster(picks.team_key(team))
    if not rows:
        return f"No player data for a team called '{team}'. Use the name as the board shows it."
    lines = [f"{'Player':28s} {'exp. min':>8s} {'pts':>5s}  played last game"]
    lines += [f"{n:28s} {m:8.0f} {p:5.1f}  {'yes' if last else 'no'}" for n, m, p, last in rows if m >= 3]
    return "\n".join(lines)


def ask(now):
    players = Players(now)
    print(note(players, now))
    while True:
        team = input("\nTeam (or press Return when done): ").strip()
        if not team:
            break
        print(roster_text(players, team))
        if picks.team_key(team) not in players.games:
            continue
        while player := input("Player who is out (Return for next team): ").strip():
            print(add(team, player, players))
    show(now)


def main():
    now = pd.Timestamp.now(tz="UTC")
    args = sys.argv[1:]
    command = args[0] if args else "show"
    if command == "add" and len(args) == 3:
        print(add(args[1], args[2], Players(now)))
        show(now)
    elif command == "remove" and len(args) == 3:
        rows = read()
        gone = ((rows.team.map(picks.team_key) == picks.team_key(args[1]))
                & rows.player.str.lower().str.contains(args[2].lower(), regex=False))
        write(rows[~gone])
        print(f"Removed {gone.sum()}.")
    elif command == "clear":
        write(read().iloc[0:0])
        print("List cleared.")
    elif command == "players" and len(args) == 2:
        print(roster_text(Players(now), args[1]))
    elif command == "ask":
        ask(now)
    elif command == "show":
        show(now)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
