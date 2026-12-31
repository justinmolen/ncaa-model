"""The model board on your phone and your computer, refreshed whenever the Mac rebuilds it.
No API calls.

    python src/40_phone_board.py install   # once: copy now, then again after every rebuild
    python src/40_phone_board.py open      # open it in your browser on the Mac
                                           # (install also puts "NCAAB Board" on your Desktop)
    python src/40_phone_board.py           # copy once by hand
    python src/40_phone_board.py status    # where it goes and when it last went
    python src/40_phone_board.py remove    # stop copying

It reads data/board.html (made by 29_board.py on every scheduled run), adds how fresh the
numbers are and Pinnacle's close with your CLV against it (once the Pinnacle logger has saved
some), fits it to small screens while keeping the full layout on a computer, and saves it to
iCloud Drive > NCAAB Board > Board.html (and data/board_all.html). A Shortcut on the phone
opens it in one tap; on any Mac signed in to your iCloud, open the same file in a browser.
Standard library only. It never calls an API and never reads .env.
"""
import csv
import html
import os
import plistlib
import re
import sqlite3
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BOARD = DATA / "board.html"
DB = DATA / "ncaab.db"
MY_BETS = DATA / "my_bets.csv"
PICKS_CLV = DATA / "picks_clv.csv"          # written by the Pinnacle logger
LOCAL_COPY = DATA / "board_all.html"
ICLOUD = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs"
FOLDER = ICLOUD / "NCAAB Board"
TARGET = FOLDER / "Board.html"
LABEL = "com.ncaab.phoneboard"
PLIST = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"
LOG = DATA / "phone_board.log"
DESKTOP_ICON = Path.home() / "Desktop" / "NCAAB Board.html"
STALE_HOURS = 8
SIGMA = {"spread": 11.2, "total": 19.9}     # same values as the Pinnacle logger
NORMAL = statistics.NormalDist()

PHONE_CSS = """
@media (max-width: 700px) {
  body{margin:10px !important;font-size:15px !important}
  h1{font-size:22px;margin:4px 0 2px} h2{font-size:18px;margin:22px 0 4px} h3{font-size:16px}
  th,td{padding:4px 6px !important;font-size:13px}
  .verdict{padding:10px 12px !important}
  summary{font-size:17px !important}
}
.scroll{-webkit-overflow-scrolling:touch}
.fresh{max-width:760px;padding:8px 12px;border:1px solid #ddd;margin:8px 0;line-height:1.5;background:#f6f8fb}
.stale{background:#fbe5e5;border-color:#e0a0a0}
"""


# ---------- small helpers ----------
def num(x):
    try:
        v = float(x)
        return None if v != v else v
    except (TypeError, ValueError):
        return None


def parse_time(s):
    if not s:
        return None
    try:
        d = datetime.fromisoformat(str(s).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def ago(when, now):
    if when is None:
        return "never"
    mins = max(0, int((now - when).total_seconds() // 60))
    if mins < 60:
        return f"{mins} min ago"
    hours = mins / 60
    return f"{hours:.0f} hr ago" if hours < 48 else f"{hours / 24:.0f} days ago"


def local(when):
    return when.astimezone().strftime("%a %b %-d, %-I:%M %p")


def esc(v):
    return html.escape(str(v))


def table(head, rows):
    cells = lambda tag, r: "".join(f"<{tag}>{esc(v)}</{tag}>" for v in r)
    return ("<div class=scroll><table><tr>" + cells("th", head) + "</tr>"
            + "".join(f"<tr>{cells('td', r)}</tr>" for r in rows) + "</table></div>")


def implied(american):
    a = float(american)
    return 100 / (a + 100) if a > 0 else -a / (-a + 100)


def to_decimal(american):
    a = float(american)
    return 1 + (a / 100 if a > 0 else 100 / -a)


def tables(con):
    return {r[0] for r in con.execute("select name from sqlite_master where type='table'")}


# ---------- freshness ----------
def freshness(now):
    built = datetime.fromtimestamp(BOARD.stat().st_mtime, timezone.utc)
    pulled = None
    if DB.exists():
        try:
            with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as con:
                if "odds_snapshots" in tables(con):
                    pulled = parse_time(con.execute("select max(captured_at) from odds_snapshots").fetchone()[0])
        except sqlite3.Error:
            pass
    stale = (now - built).total_seconds() > STALE_HOURS * 3600
    lines = [f"<b>Board built {ago(built, now)}</b> ({local(built)})",
             f"Latest odds pull: {ago(pulled, now)}" + (f" ({local(pulled)})" if pulled else "")]
    if stale:
        lines.append(f"This is more than {STALE_HOURS} hours old, so the Mac has probably been asleep or "
                     "off. Open the lid and it will catch up on its own.")
    lines.append(f"Copied {local(now)}.")
    return f"<div class='fresh{' stale' if stale else ''}'>" + "<br>".join(lines) + "</div>"


# ---------- Pinnacle closes ----------
def spread_sign(con):
    """The logger's own check: is OddsPapi's handicap team 1's? Compared with CBBD closes."""
    log = DATA / "picks_log.csv"
    if not log.exists():
        return 1
    with open(log, newline="") as f:
        cbbd = {r["game_id"]: num(r.get("closing_line")) for r in csv.DictReader(f)}
    same, flip = [], []
    for gid, t1_home, sp in con.execute(
            "select m.game_id, m.team1_is_home, c.spread_team1 from oddspapi_game_map m "
            "join oddspapi_pinnacle_closes c using (fixture_id) where c.spread_team1 is not null"):
        close = cbbd.get(str(gid))
        if close is None:
            continue
        home = sp if t1_home else -sp
        same.append(abs(home + close))
        flip.append(abs(-home + close))
    if len(same) < 10:
        return 1
    return 1 if statistics.median(same) <= statistics.median(flip) else -1


def closes_by_game(con):
    """CBBD game_id -> Pinnacle close from the home team's side."""
    sign = spread_sign(con)
    out = {}
    for (gid, t1_home, sp, nv1, total, over_nv, ml_nv1, cut) in con.execute(
            "select m.game_id, m.team1_is_home, c.spread_team1, c.spread_nv1, c.total, c.over_nv, "
            "c.ml_nv1, c.close_cut from oddspapi_game_map m join oddspapi_pinnacle_closes c using (fixture_id)"):
        home_line = None if sp is None else sign * (sp if t1_home else -sp)
        p_home = None if nv1 is None else (nv1 if t1_home else 1 - nv1)
        ml_home = None if ml_nv1 is None else (ml_nv1 if t1_home else 1 - ml_nv1)
        out[str(gid)] = dict(home_line=home_line, p_home=p_home, total=total, p_over=over_nv,
                             ml_home=ml_home, cut=cut)
    return out


def bet_clv(bet, close, home_name, away_name):
    """(Pinnacle close for the side bet, CLV points, expected value %) for one of your bets."""
    line, price = num(bet.get("line")), num(bet.get("price")) or -110
    market = (bet.get("market") or "").lower()
    if line is None:
        return None
    if market == "spread" and close["home_line"] is not None and close["p_home"] is not None:
        home = same_team(bet.get("team"), home_name, away_name)
        if home is None:
            return None
        c_line = close["home_line"] if home else -close["home_line"]
        p_side = close["p_home"] if home else 1 - close["p_home"]
        s = SIGMA["spread"]
        mu = s * NORMAL.inv_cdf(min(max(p_side, 1e-6), 1 - 1e-6)) - c_line
        p_bet = NORMAL.cdf((mu + line) / s)
        return f"{c_line:+g}", line - c_line, 100 * (p_bet * to_decimal(price) - 1)
    if market in ("over", "under") and close["total"] is not None and close["p_over"] is not None:
        s, over = SIGMA["total"], market == "over"
        mu = close["total"] + s * NORMAL.inv_cdf(min(max(close["p_over"], 1e-6), 1 - 1e-6))
        p_bet = NORMAL.cdf((mu - line) / s) if over else NORMAL.cdf((line - mu) / s)
        pts = close["total"] - line if over else line - close["total"]
        return f"{close['total']:g}", pts, 100 * (p_bet * to_decimal(price) - 1)
    return None


def key(name):
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def same_team(team, home_name, away_name):
    """True if the bet is on the home team, False if on the away team, None if unclear."""
    t = key(team)
    hit = lambda name: bool(t) and (t == key(name) or (len(t) > 3 and key(name) and (t in key(name) or key(name) in t)))
    home, away = hit(home_name), hit(away_name)
    return None if home == away else home


def pinnacle_section():
    head = "<h2>Pinnacle closing lines</h2>"
    if not DB.exists():
        return head + "<p class=text>No database found yet.</p>"
    try:
        con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    except sqlite3.Error as err:
        return head + f"<p class=text>Couldn't open the database: {esc(err)}</p>"
    with con:
        have = tables(con)
        if not {"oddspapi_pinnacle_closes", "oddspapi_game_map"} <= have:
            return head + ("<p class=text>Not saved yet. Once the free nightly Pinnacle logger is running, "
                           "each game's Pinnacle close and your CLV against it will show here.</p>")
        n, latest = con.execute("select count(*), max(fetched_at) from oddspapi_pinnacle_closes").fetchone()
        closes = closes_by_game(con)
    out = head + (f"<p class=text>{n} games saved, latest fetched {esc(local(parse_time(latest)) if parse_time(latest) else '-')}. "
                  "CLV here is against Pinnacle's close, the sharpest number. Expected value is what your "
                  "price was worth at Pinnacle's no-vig odds.</p>")
    # your real bets
    if MY_BETS.exists():
        with open(MY_BETS, newline="") as f:
            bets = list(csv.DictReader(f))
        rows, pts_all, ev_all = [], [], []
        for b in bets:
            c = closes.get(str(b.get("game_id")).split(".")[0])
            game = b.get("game") or ""
            away_name, _, home_name = game.partition(" at ")
            got = bet_clv(b, c, home_name, away_name) if c else None
            mkt = (b.get("market") or "").lower()
            pick = f"{b.get('team')} {num(b.get('line')):+g}" if mkt == "spread" and num(b.get("line")) is not None \
                else f"{mkt.title()} {b.get('line')}"
            if got:
                pts_all.append(got[1])
                ev_all.append(got[2])
                rows.append([b.get("date"), game, pick, b.get("price"), got[0], f"{got[1]:+.1f}", f"{got[2]:+.1f}%"])
            else:
                rows.append([b.get("date"), game, pick, b.get("price"), "-", "-", "-"])
        if rows:
            summary = (f"{len(pts_all)} of {len(rows)} bets have a Pinnacle close" +
                       (f": average CLV {statistics.mean(pts_all):+.2f} pts, expected value "
                        f"{statistics.mean(ev_all):+.1f}%, {sum(p > 0 for p in pts_all)} beat the close."
                        if pts_all else "."))
            out += (f"<h3>My bets vs Pinnacle</h3><p>{esc(summary)}</p>"
                    + table(["Date", "Game", "Bet", "Price", "Pinnacle close", "CLV", "EV"],
                            sorted(rows, key=lambda r: str(r[0]), reverse=True)[:30]))
    # paper picks, as scored by the logger
    if PICKS_CLV.exists():
        with open(PICKS_CLV, newline="") as f:
            picks = [r for r in csv.DictReader(f) if num(r.get("clv_pts")) is not None]
        for label, group in (("Paper spreads, all logged games", picks),
                             ("Paper spreads, 6+ point gaps", [r for r in picks if str(r.get("qualifies")) == "True"])):
            if not group:
                continue
            pts = [num(r["clv_pts"]) for r in group]
            ev = [num(r.get("clv_ev_pct_at_minus110")) or 0 for r in group]
            out += (f"<p><b>{esc(label)}:</b> {len(group)} pick{'s' * (len(group) != 1)}, average CLV {statistics.mean(pts):+.2f} pts, "
                    f"{statistics.mean(ev):+.1f}% expected value at -110, {sum(p > 0 for p in pts)} beat the close.</p>")
        recent = sorted(picks, key=lambda r: r.get("tipoff") or "", reverse=True)[:20]
        if recent:
            out += table(["Tip", "Game", "Pick", "Pinnacle close", "CLV", "Result"],
                         [[(parse_time(r.get("tipoff")).astimezone().strftime("%b %-d") if parse_time(r.get("tipoff")) else "-"),
                           f"{r.get('away')} at {r.get('home')}", r.get("pick"),
                           r.get("pin_close_side_line") or "-", f"{num(r['clv_pts']):+.1f}", r.get("result") or "-"]
                          for r in recent])
    return out


# ---------- build and copy ----------
def build(now):
    page = BOARD.read_text(encoding="utf-8")
    page = page.replace("<meta charset=utf-8>", "<meta charset=utf-8><meta name=color-scheme content=light>", 1)
    page = page.replace("</style>", PHONE_CSS + "</style>", 1) if "</style>" in page \
        else page.replace("<body>", f"<body><style>{PHONE_CSS}</style>", 1)
    top = freshness(now)
    page = (page.replace("<h1>Model board</h1>", "<h1>Model board</h1>" + top, 1)
            if "<h1>Model board</h1>" in page else top + page)
    pin = pinnacle_section()
    marker = "<details><summary>"
    return page.replace(marker, pin + marker, 1) if marker in page else page + pin


def write_atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def copy_once():
    now = datetime.now(timezone.utc)
    if not BOARD.exists():
        print(f"{now:%F %H:%M} No {BOARD} yet. Run: python src/29_board.py --no-open")
        return 1
    page = build(now)
    write_atomic(LOCAL_COPY, page)
    if not ICLOUD.exists():
        print(f"{now:%F %H:%M} iCloud Drive isn't on this Mac (no {ICLOUD}). Turn it on in System "
              f"Settings > your name > iCloud > iCloud Drive. Saved {LOCAL_COPY} only.")
        return 2
    try:
        write_atomic(TARGET, page)
    except PermissionError:
        print(f"{now:%F %H:%M} macOS blocked writing to iCloud Drive (Operation not permitted). "
              f"Fix: System Settings > Privacy & Security > Full Disk Access, press +, then Cmd+Shift+G "
              f"and paste {real_python()} and switch it on. Then run: python src/40_phone_board.py")
        return 3
    print(f"{now:%F %H:%M} Board copied to iCloud Drive > NCAAB Board > Board.html")
    return 0


def real_python():
    return os.path.realpath(sys.executable)


# ---------- desktop ----------
def desktop_icon():
    """A Desktop item that opens the latest board in your browser with a double-click."""
    try:
        if DESKTOP_ICON.is_symlink() or DESKTOP_ICON.exists():
            if os.path.realpath(DESKTOP_ICON) == os.path.realpath(LOCAL_COPY):
                print("Desktop icon \"NCAAB Board\" is already there.")
                return
            print(f"Left your existing {DESKTOP_ICON} alone; no Desktop icon added.")
            return
        DESKTOP_ICON.symlink_to(LOCAL_COPY)
        print("Added \"NCAAB Board\" to your Desktop: double-click it to open the board.")
    except OSError as err:
        print(f"Couldn't add the Desktop icon ({err.strerror}). Use: python src/40_phone_board.py open")


# ---------- timer ----------
def install():
    code = copy_once()  # from Terminal, so macOS can ask about iCloud Drive here if it wants to
    if code == 1:
        print("Install anyway: it will copy as soon as the board exists.")
    desktop_icon()
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_bytes(plistlib.dumps({
        "Label": LABEL,
        "ProgramArguments": [sys.executable, str(Path(__file__).resolve())],
        "WorkingDirectory": str(ROOT),
        "WatchPaths": [str(BOARD)],           # copy right after each rebuild
        "StartInterval": 3600,                # and hourly, so the age shown stays right
        "ThrottleInterval": 20,
        "RunAtLoad": True,
        "StandardOutPath": str(LOG),
        "StandardErrorPath": str(LOG),
    }))
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"], capture_output=True)
    subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(PLIST)], check=True)
    time.sleep(6)
    tail = LOG.read_text(errors="replace").strip().splitlines()[-1:] if LOG.exists() else []
    print("Timer installed. Its first run said:", tail[0] if tail else "(nothing yet, check data/phone_board.log)")
    if tail and "blocked" in tail[0]:
        print("The timer itself needs Full Disk Access; follow the fix in that line, then run install again.")


def remove():
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"], capture_output=True)
    PLIST.unlink(missing_ok=True)
    if DESKTOP_ICON.is_symlink() and os.path.realpath(DESKTOP_ICON) == os.path.realpath(LOCAL_COPY):
        DESKTOP_ICON.unlink()
    print("Stopped copying the board to your phone. Board.html stays in iCloud Drive until you delete it.")


def status():
    print(f"Board on the Mac: {BOARD} ({'exists' if BOARD.exists() else 'missing'})")
    print(f"Phone copy:       {TARGET} ({'exists' if TARGET.exists() else 'missing'})")
    print(f"Timer:            {'installed' if PLIST.exists() else 'not installed'}")
    print(f"Desktop icon:     {'yes' if DESKTOP_ICON.is_symlink() else 'no'}")
    if LOG.exists():
        print("Last log lines:\n  " + "\n  ".join(LOG.read_text(errors="replace").strip().splitlines()[-3:]))


def main():
    os.chdir(ROOT)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "install":
        install()
    elif cmd == "remove":
        remove()
    elif cmd == "status":
        status()
    elif cmd == "open":
        code = copy_once()
        if LOCAL_COPY.exists():
            subprocess.run(["open", str(LOCAL_COPY)])
        sys.exit(0 if code in (0, 2, 3) else code)
    else:
        sys.exit(copy_once())


if __name__ == "__main__":
    main()
