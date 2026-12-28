# ncaab-model

Point-in-time (PIT) walk-forward NCAAB efficiency and calibration framework.

## Scripts
- `scripts/fit_walk_forward.py` — Walk-forward shrinkage (`k`), home-court advantage (`HCA`), and Gaussian win-probability baseline on `games_backtest_d1`.
- `scripts/fit_walk_forward_sos.py` — Iterative SOS-residual efficiency deconvolution comparison.
- `scripts/calibration_report.py` — Out-of-sample reliability bins, ECE, log-loss diagnostics, and ATS edge-bucket reporting.

## Usage
```bash
PYTHONPATH=scripts python scripts/fit_walk_forward.py --db data/ncaab.db --min-train-games 250 --refit-every-days 7
```

## Moneyline experiment

The moneyline experiment is isolated on the `moneyline-experiment` branch.
It uses the captured `h2h` and `spreads` markets to compare model win
probabilities with two-way no-vig sportsbook probabilities.

Run after collecting odds snapshots:

```bash
python src/07_poll_odds.py
python src/12_moneyline_signals.py
```

The script writes both sides of qualifying event/book moneylines to
`moneyline_signals`. The `is_close_spread` flag identifies games whose
latest available home spread is within 6.5 points of pick'em. Adjust the
threshold and assumed margin standard deviation with:

```bash
python src/12_moneyline_signals.py --close-spread-max 4.5 --sigma 11
```

The model ratings are rebuilt separately for each game using only
`games_backtest_d1` observations dated before that game's scheduled tip.
The default `SPREAD_SIGMA = 11.0` is inherited as an initial assumption,
not a moneyline-calibrated estimate. Treat edge and expected ROI as
experimental diagnostics until validated with a proper chronological
out-of-sample backtest. The script does not place bets.

## Historical moneyline backtest

After enough pre-tip h2h and spread snapshots have been collected, run:

```bash
python scripts/backtest_moneyline.py
```

The backtest:
- Uses the latest h2h and spread snapshots captured before scheduled tip.
- Restricts the sample to games with an available closing/near-tip spread
  within 6.5 points of pick'em.
- Joins completed outcomes from `games_backtest_d1` by team pair and date.
- Rebuilds EWMA team ratings using only games dated before each event.
- Reports model vs. no-vig market log loss and Brier score, plus flat-stake
  ROI at probability-edge thresholds.
- Exports matched observations to `data/moneyline_backtest.csv`.

Options:

```bash
python scripts/backtest_moneyline.py --close-spread-max 4.5 --min-edge-pp 2 --sigma 11
```

This backtest requires historical `h2h` snapshots. Adding `h2h` to the
poller does not create historical odds retroactively. If the database only
contains recent snapshots, the matched sample will be small or empty.
Results are exploratory until there is a sufficiently large chronological
sample and calibration is assessed on a held-out period.
