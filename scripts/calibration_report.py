"""Out-of-sample reliability bins, log-loss diagnostics, and ATS cover rate."""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np


@dataclass
class OOSRecord:
    game_date: str
    context: str
    pred_margin: float
    actual_margin: float
    p1_win: float
    y1_win: float  # 1.0, 0.5 (push/tie), or 0.0
    market_spread_t1: float | None = None


def print_calibration_report(
    records: list[OOSRecord],
    n_bins: int = 10,
    eps: float = 1e-6,
) -> None:
    if not records:
        print("No OOS records to evaluate.")
        return

    bin_recs = [r for r in records if r.y1_win in (0.0, 1.0)]
    ps = np.array([min(max(r.p1_win, eps), 1.0 - eps) for r in bin_recs], dtype=float)
    ys = np.array([r.y1_win for r in bin_recs], dtype=float)

    print(f"\n=== Probability Calibration ({len(bin_recs)} non-tie games) ===")
    print(f"{'Bin':>11s}  {'n':>5s}  {'Mean P':>8s}  {'Actual':>8s}  {'Gap':>8s}  {'LogLoss':>8s}")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (ps >= lo) & (ps < hi if i < n_bins - 1 else ps <= hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        p_mean = float(np.mean(ps[mask]))
        y_mean = float(np.mean(ys[mask]))
        gap = y_mean - p_mean
        ll_bin = float(
            np.mean(-(ys[mask] * np.log(ps[mask]) + (1.0 - ys[mask]) * np.log(1.0 - ps[mask])))
        )
        ece += (cnt / len(bin_recs)) * abs(gap)
        print(f"[{lo:4.1f}, {hi:4.1f}]  {cnt:5d}  {p_mean:8.4f}  {y_mean:8.4f}  {gap:+8.4f}  {ll_bin:8.4f}")

    model_ll = float(np.mean(-(ys * np.log(ps) + (1.0 - ys) * np.log(1.0 - ps))))
    brier = float(np.mean((ps - ys) ** 2))
    base_p = float(np.clip(np.mean(ys), eps, 1.0 - eps))
    base_ll = float(-(base_p * math.log(base_p) + (1.0 - base_p) * math.log(1.0 - base_p)))
    coin_ll = math.log(2.0)

    hi_conf = (ps >= 0.80) | (ps <= 0.20)
    hi_ll = (
        float(np.mean(-(ys[hi_conf] * np.log(ps[hi_conf]) + (1.0 - ys[hi_conf]) * np.log(1.0 - ps[hi_conf]))))
        if np.any(hi_conf)
        else float("nan")
    )

    print("\n=== Log-Loss Diagnostics ===")
    print(f"Model Log-Loss:         {model_ll:.4f}  (Brier: {brier:.4f}, ECE: {ece:.4f})")
    print(f"Base-Rate Log-Loss:     {base_ll:.4f}  (mean y1 = {base_p:.4f})")
    print(f"50/50 Coin Log-Loss:    {coin_ll:.4f}")
    print(f"Skill vs Base-Rate:     {base_ll - model_ll:+.4f}  (positive = better)")
    print(f"High-Conf (<=.2/>=.8):  {hi_ll:.4f}  (n={int(np.sum(hi_conf))})")

    ats_recs = [r for r in records if r.market_spread_t1 is not None]
    print(f"\n=== Spread Cover Rate / ATS ({len(ats_recs)} games with market spread) ===")
    if not ats_recs:
        print("  (No market_spread_t1 values populated — join closing/opening lines to enable ATS.)")
        return

    buckets = [
        ("0.0 - 1.5", 0.0, 1.5),
        ("1.5 - 3.0", 1.5, 3.0),
        ("3.0 - 5.0", 3.0, 5.0),
        ("5.0 - 8.0", 5.0, 8.0),
        ("8.0+", 8.0, 999.0),
    ]
    print(f"{'Edge Bucket':>12s}  {'W':>4s}  {'L':>4s}  {'P':>4s}  {'Cover%':>7s}  {'ROI@-110':>9s}")
    for label, lo, hi in buckets:
        w = l = p = 0
        for r in ats_recs:
            mkt_margin_t1 = -float(r.market_spread_t1)
            edge = r.pred_margin - mkt_margin_t1
            if not (lo <= abs(edge) < hi):
                continue
            ats_result_t1 = r.actual_margin + float(r.market_spread_t1)
            if ats_result_t1 == 0.0:
                p += 1
            elif (edge > 0 and ats_result_t1 > 0) or (edge < 0 and ats_result_t1 < 0):
                w += 1
            else:
                l += 1

        decided = w + l
        cover_pct = (100.0 * w / decided) if decided > 0 else float("nan")
        roi = ((w * (100.0 / 110.0) - l) / decided * 100.0) if decided > 0 else float("nan")
        print(f"{label:>12s}  {w:4d}  {l:4d}  {p:4d}  {cover_pct:6.2f}%  {roi:+8.2f}%")
