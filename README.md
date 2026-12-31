# ncaab-model

College basketball ratings, backtests and a daily paper-pick log.

**No betting edge is proven yet.** Totals line movement looked promising in backtests.
The board (`src/29_board.py`) tests one rule, totals at the opener, and says "No bets" until
50+ graded picks average +1 CLV and win 52.4%+. Everything else on it is research.

## Daily use
```bash
python src/19_daily_picks.py    # log new picks and grade finished games
```
Writes `data/picks_log.csv` (not in git, so back it up). Rules under test: a 6+ point gap
between model and spread; a spread predicted to move 0.75+; a total predicted to move 1.5+.
`pip install scikit-learn` is needed for the full movement model. Torvik's projection is recorded beside each pick, not blended.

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
| `src/21_backtest_line_movement.py` | First spread movement model |
| `src/24_backtest_absences.py` | Effect of missing regulars |
| `src/26_line_model.py` | Current ratings, spread and total movement |
| `src/33_test_totals_edge.py` | Totals lead at the opener, and after the line has moved |

Run with `PYTHONPATH=src`.

## Other tools
- `src/07_poll_odds.py`: saves odds snapshots.
- `src/34_waiting_games.py`: free check, logged noon to 9 PM Eastern, of which games of tomorrow still lack a total.
- `src/22_line_shop.py`: books offering a better spread than the market.
- `src/23_pull_players.py`: player box scores.
- `src/01_pull_torvik_hist.py`, `src/06_save_d1_baseline.py`, `scripts/`: Torvik-based
  walk-forward work. Its historical ratings appear to include later results, so its
  error figures are optimistic.
- `scripts/leak_check.py`: run before and after games to see whether Torvik values change.
- `archive/`: old scripts, unmaintained.

- `src/31_line_tracker.py`: opening line, line history and CLV for your bets and paper picks (also on the board).
- Scheduled runs copy the pick logs, bets and odds database to `data/backups/<weekday>`.
- `src/32_whos_out.py`: list players who are out and see how our spread and total change.
- `src/40_phone_board.py`: copies the board, with how fresh it is and Pinnacle closes, to iCloud Drive > NCAAB Board after every rebuild, for your phone and computer (`install` once; it also adds a "NCAAB Board" Desktop icon). No API calls.
