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
