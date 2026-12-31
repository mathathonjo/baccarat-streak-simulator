"""
test_engine.py -- sanity checks a viewer can run: `python test_engine.py`
"""
import numpy as np
from baccarat import banker_draws, simulate_shoe, F_WIN
from bigroad import (V_MIN, V_TOL, V_CLU, VARIANT_NAMES, big_road_string,
                     lian_tiao_string, jump_zone, is_signal)
from simulate import signals_for_shoe


def r_of(seq):
    d = [c for c in seq if c != "T"]
    return np.array([0] + [1 if d[i] == d[i - 1] else 0 for i in range(1, len(d))], dtype=np.int8)


def test_tableau():
    # Banker total 3 draws unless Player's third card is 8
    assert banker_draws(3, 8) is False or banker_draws(3, 8) == 0
    assert banker_draws(3, 9)
    assert banker_draws(6, 6) and banker_draws(6, 7) and not banker_draws(6, 5)
    assert banker_draws(5, 4) and not banker_draws(5, 3)
    assert banker_draws(4, 2) and not banker_draws(4, 1) and not banker_draws(4, 8)
    assert not banker_draws(7, 6)
    assert banker_draws(5, -1) and not banker_draws(6, -1)


def test_signal():
    # 15 streaky beads, then 6 single jumps, then a repeat
    cluster = "BBBPPBBBPPPBBPP"         # 15 beads, many 連, ends with a 2-column
    seq = cluster + "BPBPBP" + "P"      # cluster | B P B P B P (6 單跳) | P (連)
    r = r_of(seq)
    j = len(r) - 1
    net, s = jump_zone(r, j, 0)
    assert net == 6, (net, lian_tiao_string(seq))
    flags = {VARIANT_NAMES[v]: bool(is_signal(r, j, V_MIN[v], V_TOL[v], V_CLU[v]))
             for v in range(len(V_MIN))}
    assert flags["S6"] and flags["VIDEO"] and flags["S6_CLUSTER"] and not flags["S8"], flags
    # only 5 jumps -> no S6 signal
    seq2 = cluster + "BPBPB" + "B"
    r2 = r_of(seq2)
    assert not is_signal(r2, len(r2) - 1, 6, 0, 0)
    # tolerant: B P B P PB P B (one isolated 連 inside) -> net = 7 jumps - 1 = 6
    seq3 = cluster + "BPBPPBPB" + "B"
    r3 = r_of(seq3)
    assert not is_signal(r3, len(r3) - 1, 6, 0, 0)
    assert is_signal(r3, len(r3) - 1, 6, 2, 0), lian_tiao_string(seq3)
    # ties are ignored
    seq4 = cluster + "BPTBPTBP" + "P"
    r4 = r_of(seq4)
    assert is_signal(r4, len(r4) - 1, 6, 0, 0)
    print("big road of test:", big_road_string(seq4))
    # window logic on a real-looking sequence: trigger index is the 連 hand
    win = np.array([{"B": 0, "P": 1, "T": 2}[c] for c in seq + "BBPPBPBBPPBB"])
    logs, _ = signals_for_shoe(win, np.zeros(len(win)), V_MIN, V_TOL, V_CLU)
    assert len(seq) - 1 in logs[VARIANT_NAMES.index("S6")], logs


def test_reproducible():
    a, _ = simulate_shoe(1, 7)
    b, _ = simulate_shoe(1, 7)
    assert (a == b).all()
    assert 70 <= len(a) <= 95


if __name__ == "__main__":
    test_tableau(); test_signal(); test_reproducible()
    print("all tests passed")
