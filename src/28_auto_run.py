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
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABEL = "com.ncaab.autorun"
PLIST = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"
STATE = ROOT / "data"
HOURS = {"poll": (10, 14, 18, 21),  # odds prices: about 3 credits each
         "full": (9, 19),           # picks with results: 9 CBBD calls
         "quick": (13, 16)}         # new lines only: 2 CBBD calls
EARLY = timedelta(minutes=2)


def last_slot(job, now):
    """The most recent scheduled time for this job that is not in the future."""
    days = (now.date(), now.date() - timedelta(days=1))
    return max(t for d in days for h in HOURS[job]
               if (t := datetime(d.year, d.month, d.day, h)) <= now)


def last_run(job):
    stamp = STATE / f".last_{job}"
    return datetime.fromisoformat(stamp.read_text().strip()) if stamp.exists() else datetime.min


def due(now):
    jobs = [j for j in HOURS if last_run(j) < last_slot(j, now)]
    if "full" in jobs and "quick" in jobs:  # a full run already covers new lines
        jobs.remove("quick")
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
    now = datetime.now()
    jobs = due(now + EARLY)  # the scheduler can fire a moment before the hour
    if not jobs:
        print(f"{now:%F %T}: nothing due", flush=True)
        return
    if not online():
        print(f"{now:%F %H:%M}: no connection, will try again at the next time")
        return
    # prices first so the picks see them, line shop last so it sees new picks
    polled = "poll" in jobs and script("07_poll_odds.py")
    if polled:
        done("poll", now)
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


def unload():
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"], capture_output=True)


def install():
    STATE.mkdir(exist_ok=True)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    log = str(STATE / "auto_run.log")
    hours = sorted({h for job in HOURS.values() for h in job})
    PLIST.write_bytes(plistlib.dumps({
        "Label": LABEL,
        "ProgramArguments": [sys.executable, str(Path(__file__).resolve())],
        "WorkingDirectory": str(ROOT),
        "StartCalendarInterval": [{"Hour": h, "Minute": 0} for h in hours],
        "RunAtLoad": True,
        "StandardOutPath": log,
        "StandardErrorPath": log,
    }))
    unload()
    subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(PLIST)], check=True)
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
        for job in HOURS:
            when = last_run(job)
            print(f"{job:6s} last ran {'never' if when == datetime.min else f'{when:%a %b %d %H:%M}'}")
    else:
        run()


if __name__ == "__main__":
    main()
