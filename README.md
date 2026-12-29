# ncaab-model

College basketball ratings, backtests and a daily paper-pick log.

**No betting edge has been shown.** Treat picks as paper trades until the log says otherwise.

## Daily use
```bash
python src/19_daily_picks.py    # log new picks and grade finished games
```
Writes `data/picks_log.csv` (not in git, so back it up). The rule under test is a 6+ point
gap between model and spread. Torvik's projection is recorded beside each pick, not blended.

Needs `CBBD_API_KEY` in `.env` and these downloads:
```bash
python src/15_pull_cbbd.py --seasons 2024 2025 2026 2027
python src/17_pull_rosters.py
```

## Backtests (ratings use only earlier games)
| Script | Tests |
|---|---|
| `src/16_backtest_pit.py` | Ratings against spreads and totals |
| `src/18_backtest_preseason.py` | Roster-based preseason ratings |
| `src/20_backtest_moneyline.py` | Positive-EV moneyline bets |

Run with `PYTHONPATH=src`.

## Other tools
- `src/07_poll_odds.py`: saves odds snapshots.
- `src/01_pull_torvik_hist.py`, `src/06_save_d1_baseline.py`, `scripts/`: Torvik-based
  walk-forward work. Its historical ratings appear to include later results, so its
  error figures are optimistic.
- `scripts/leak_check.py`: run before and after games to see whether Torvik values change.
- `archive/`: old scripts, unmaintained.
