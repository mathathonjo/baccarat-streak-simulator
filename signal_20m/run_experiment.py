"""
run_experiment.py -- run the full Monte-Carlo study and save raw counters.

    python run_experiment.py --shoes 20000000      # ~10 min on 4 cores
    python show_result.py                          # print the results

Raw counters go to counters.npz so the report can be regenerated/audited
without re-simulating.
"""
import argparse
import json
import time

import numpy as np

from exact import exact_summary
from simulate import run_batch
from bigroad import V_MIN, V_TOL, V_CLU, VARIANT_NAMES

SEED = 20261217


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shoes", type=int, default=20_000_000)
    ap.add_argument("--batch", type=int, default=1_000_000)
    ap.add_argument("--decks", type=int, default=8)
    ap.add_argument("--cut", type=int, default=14, help="cut card: cards from end")
    ap.add_argument("--burn", action="store_true")
    ap.add_argument("--no-extra-hand", action="store_true")
    ap.add_argument("--out", default="counters.npz")
    a = ap.parse_args()

    ex = exact_summary(a.decks)
    probs = np.array([ex["P_banker"] - ex["P_banker_win_6"], ex["P_banker_win_6"],
                      ex["P_player"], ex["P_tie"]])
    tot = None
    t0 = time.time()
    done = 0
    while done < a.shoes:
        n = min(a.batch, a.shoes - done)
        out = run_batch(SEED, done, n, 64, a.decks, a.cut, a.burn, not a.no_extra_hand,
                        probs, V_MIN, V_TOL, V_CLU)
        tot = list(out) if tot is None else [x + y for x, y in zip(tot, out)]
        done += n
        print(f"{done:,} shoes  {time.time() - t0:.0f}s", flush=True)
    names = ["G", "ZR", "POS", "SIG_I", "SIG_F", "NSIG", "STR"]
    meta = dict(seed=SEED, shoes=a.shoes, decks=a.decks, cut_from_end=a.cut, burn=a.burn,
                extra_hand_after_cut=not a.no_extra_hand, variants=VARIANT_NAMES,
                runtime_sec=time.time() - t0)
    np.savez(a.out, **dict(zip(names, tot)), meta=json.dumps(meta))
    print("saved", a.out)


if __name__ == "__main__":
    main()
