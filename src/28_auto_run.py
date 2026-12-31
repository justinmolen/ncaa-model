"""Run the pulls on schedule, catching up when the Mac wakes or you log in.

    python src/28_auto_run.py install    # set it up (replaces the cron jobs)
    python src/28_auto_run.py status     # when each job last ran
    python src/28_auto_run.py remove     # turn it off

A job is run only if one of its times has passed since it last succeeded, so
missed times are caught up once and API use never exceeds the schedule.
"""
import os
import plistlib
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
LABEL = "com.ncaab.autorun"
PLIST = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"
STATE = ROOT / "data"
# Eastern times, wherever the Mac is. DraftKings and FanDuel were posting the next day's
# totals between about 3 and 4 PM Eastern (Dec 28-31 polls), so most polls sit there.
EASTERN = ZoneInfo("America/New_York")
TIMES = {"poll": ("10:00", "12:00", "18:30"),  # spreads and totals: 2 odds credits each
         "totals": ("14:00", "14:45", "15:15", "15:45", "16:15", "17:00", "21:00"),  # 1 credit each
         "full": ("10:00",),                    # picks with results: 9 CBBD calls
         "quick": ("16:15", "18:30", "21:00")}  # new lines only: 2 CBBD calls
EARLY = timedelta(minutes=2)
NEVER = datetime.min.replace(tzinfo=timezone.utc)


def last_slot(job, now):
    """The most recent scheduled time for this job that is not in the future."""
    days = (now.date(), now.date() - timedelta(days=1))
    return max(t for d in days for clock in TIMES[job]
               if (t := datetime.combine(d, datetime.strptime(clock, "%H:%M").time(), EASTERN)) <= now)


def last_run(job):
    stamp = STATE / f".last_{job}"
    if not stamp.exists():
        return NEVER
    return datetime.fromisoformat(stamp.read_text().strip()).astimezone(EASTERN)  # old stamps: local time


def due(now):
    jobs = [j for j in TIMES if last_run(j) < last_slot(j, now)]
    if "full" in jobs and "quick" in jobs:  # a full run already covers new lines
        jobs.remove("quick")
    if "poll" in jobs and "totals" in jobs:  # and a full poll covers totals
        jobs.remove("totals")
    return jobs


def online(wait=600):
    """Wi-Fi can take a moment after waking."""
    end = time.time() + wait
    while True:
        try:
            socket.create_connection(("api.the-odds-api.com", 443), timeout=10).close()
            return True
        except OSError:
            if time.time() > end:
                return False
            time.sleep(15)


def script(name, *args):
    print(f"--- {datetime.now():%F %H:%M} {name} {' '.join(args)}", flush=True)
    return subprocess.run([sys.executable, f"src/{name}", *args], cwd=ROOT).returncode == 0


def done(job, now):
    # never stamp earlier than the slot just served, or it would run twice
    when = max(now, last_slot(job, now + EARLY))
    (STATE / f".last_{job}").write_text(when.isoformat(timespec="seconds"))


def run():
    now = datetime.now(EASTERN)
    jobs = due(now + EARLY)  # the scheduler can fire a moment before the hour
    if not online():
        if jobs:
            print(f"{now:%F %H:%M}: no connection, will try again at the next time")
        return
    known = openers_caught()
    script("34_opener_watch.py")  # every 15 minutes; free unless a new total is up
    if not jobs:
        if openers_caught() > known:  # rate new games while the opener is still there
            script("29_board.py", "--no-open")
        return
    # prices first so the picks see them, line shop last so it sees new picks
    polled = "poll" in jobs and script("07_poll_odds.py")
    if polled:
        done("poll", now)
        done("totals", now)
    if "totals" in jobs and script("07_poll_odds.py", "--totals"):
        done("totals", now)
    if "full" in jobs and script("19_daily_picks.py"):
        done("full", now)
        done("quick", now)
    if "quick" in jobs and script("19_daily_picks.py", "--quick"):
        done("quick", now)
    if polled:
        script("22_line_shop.py")
    weekly_players(now)
    script("29_board.py", "--no-open")
    try:
        backup(now)
    except (OSError, sqlite3.Error) as err:
        print(f"Backup failed: {err}")


def openers_caught():
    try:
        with sqlite3.connect(STATE / "ncaab.db", timeout=30) as conn:
            return conn.execute("select count(*) from openers").fetchone()[0]
    except sqlite3.Error:
        return 0


def weekly_players(now):
    """Player box scores once a week (1 or 2 CBBD calls), for 32_whos_out.py."""
    if now - last_run("players") < timedelta(days=7):
        return
    season = now.year + (now.month >= 11)
    if script("23_pull_players.py", "--seasons", str(season)):
        (STATE / ".last_players").write_text(now.isoformat(timespec="seconds"))


def backup(now):
    """Copy what cannot be downloaded again into data/backups/<weekday> (seven days kept)."""
    dest = STATE / "backups" / f"{now:%a}"
    dest.mkdir(parents=True, exist_ok=True)
    for f in STATE.glob("*.csv"):  # bets, picks and line logs
        shutil.copyfile(f, dest / f.name)
    db = STATE / "ncaab.db"  # odds history
    if db.exists():
        source, copy = sqlite3.connect(db), sqlite3.connect(dest / db.name)
        with copy:
            source.backup(copy)
        source.close()
        copy.close()


def remove_cron():
    old = subprocess.run(["crontab", "-l"], capture_output=True, text=True).stdout
    keep = [line for line in old.splitlines()
            if not any(s in line for s in ("07_poll_odds", "19_daily_picks", "22_line_shop"))]
    if len(keep) != len(old.splitlines()):
        backup = STATE / "crontab_backup.txt"
        backup.write_text(old)
        subprocess.run(["crontab", "-"], input="".join(f"{x}\n" for x in keep), text=True, check=True)
        print(f"Removed the old cron jobs (copy saved in {backup}).")


def remove_other_timers():
    """Turn off any other timer that also polls odds, so credits are not spent twice."""
    for plist in PLIST.parent.glob("*.plist"):
        if plist == PLIST or b"07_poll_odds" not in plist.read_bytes():
            continue
        subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}", str(plist)], capture_output=True)
        kept = STATE / f"{plist.name}.off"
        shutil.move(plist, kept)
        print(f"Turned off a second odds timer, {plist.stem} (copy saved in {kept}).")


def unload():
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"], capture_output=True)


def install():
    STATE.mkdir(exist_ok=True)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    log = str(STATE / "auto_run.log")
    PLIST.write_bytes(plistlib.dumps({
        "Label": LABEL,
        "ProgramArguments": [sys.executable, str(Path(__file__).resolve())],
        "WorkingDirectory": str(ROOT),
        "StartCalendarInterval": [{"Minute": m} for m in (0, 15, 30, 45)],
        "RunAtLoad": True,
        "StandardOutPath": log,
        "StandardErrorPath": log,
    }))
    unload()
    subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(PLIST)], check=True)
    remove_other_timers()
    remove_cron()  # only after the new schedule has loaded
    print(f"Installed. Anything due is running now; see {log}")


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else "run"
    if command == "install":
        install()
    elif command == "remove":
        unload()
        PLIST.unlink(missing_ok=True)
        print("Automatic runs are off.")
    elif command == "status":
        for job in TIMES:
            when = last_run(job)
            print(f"{job:6s} last ran {'never' if when == NEVER else f'{when:%a %b %d %H:%M} Eastern'}")
    else:
        run()


if __name__ == "__main__":
    main()
