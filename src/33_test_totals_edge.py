"""Does the totals lead hold up, and does it survive once the line has moved?

    PYTHONPATH=src python src/33_test_totals_edge.py

A pick: total predicted to move 1.5+, with our total 2+ points the same way.
Each period is predicted by a movement model fitted on other games. The last
one, Feb-Apr 2025, was not used to find the rule, but its movement model learns
from later seasons and the ratings were tuned on that season.
Ratings here include the night before each game, but lines open before those
games end. Leaving that night out gives 325-243, 96-63 and 42-41 at the opener
(branch totals-candidate, experiments/), so read these results as a bit high.
"""
import datetime as dt
import importlib

import numpy as np
import pandas as pd

lm = importlib.import_module("26_line_model")


def wl(r):
    w, l = int((r > 0).sum()), int((r < 0).sum())
    return f"{w}-{l} ({w / (w + l):.1%})" if w + l else "none"


def main():
    data = {s: d.dropna(subset=["hp", "t_open", "t_close"]) for s, d in lm.build(first_out=2025).items()}
    new_year = dt.date(2026, 1, 1)
    last = data[2026]
    tests = {"Jan-Apr 2026": (last[last.day < new_year], last[last.day >= new_year]),
             "Nov-Dec 2026": (last, data[2027]),
             "Feb-Apr 2025": (pd.concat([last, data[2027]]), data[2025])}
    for name, (fit, test) in tests.items():
        train = lm.with_reference(fit, "t_open", "t_open")
        moves = (train.t_close - train.t_open).to_numpy()
        for label, part in (("at the opener", 0), ("half the move gone", 0.5), ("at the close", 1)):
            now = test.assign(now=test.t_open + part * (test.t_close - test.t_open))
            pred = lm.movement(train, lm.with_reference(now, "now", "now"), lm.TOTAL_COLS, moves)
            side = np.sign(pred)
            pick = (np.abs(pred) >= 1.5) & (side * (now.model_total - now.now) >= 2)
            clv = (side * (now.t_close - now.now))[pick].mean()
            print(f"{name}, {label:19s} {wl((side * (now.hp + now.ap - now.now))[pick])}  CLV {clv:+.2f}")
        gap = test.model_total - test.t_open
        away = np.sign(gap) * (test.t_close - test.t_open) <= -1
        print(f"{name}, line moved 1+ against us: our side at the close "
              f"{wl((np.sign(gap) * (test.hp + test.ap - test.t_close))[away & (gap.abs() < 15)])}")


if __name__ == "__main__":
    main()
