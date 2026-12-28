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
