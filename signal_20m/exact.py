"""
exact.py -- exact (combinatorial) probabilities for one hand dealt from a
FULL, freshly shuffled N-deck shoe. No simulation: every ordered sequence of
up to 6 cards is enumerated over the 13 ranks with its exact probability
(drawing without replacement), using the same third-card rules as baccarat.py.

Also derives the house edge of the main bets and the side bets that the video
tells students to put the "5% commission" on (Lucky 6, pairs, Dragon 7, Tie).
"""
import json
import numpy as np
from numba import njit

from baccarat import banker_draws, value


@njit(cache=True)
def enumerate_hand(n_decks):
    cnt = np.full(14, 4 * n_decks, dtype=np.int64)   # index 1..13 used
    cnt[0] = 0
    total = 52 * n_decks
    # acc: 0 B, 1 P, 2 T, 3 B-win-6 2-card, 4 B-win-6 3-card, 5 P pair,
    #      6 B pair, 7 Dragon7 (B wins with 3-card 7), 8 B win with 3 cards
    acc = np.zeros(9)
    for p1 in range(1, 14):
        w1 = cnt[p1] / total; cnt[p1] -= 1
        for b1 in range(1, 14):
            w2 = w1 * cnt[b1] / (total - 1); cnt[b1] -= 1
            for p2 in range(1, 14):
                w3 = w2 * cnt[p2] / (total - 2); cnt[p2] -= 1
                for b2 in range(1, 14):
                    w4 = w3 * cnt[b2] / (total - 3); cnt[b2] -= 1
                    if p1 == p2:
                        acc[5] += w4
                    if b1 == b2:
                        acc[6] += w4
                    pt0 = (value(p1) + value(p2)) % 10
                    bt0 = (value(b1) + value(b2)) % 10
                    if pt0 >= 8 or bt0 >= 8:
                        _score(pt0, bt0, 2, w4, acc)
                    elif pt0 >= 6:                    # Player stands
                        if banker_draws(bt0, -1):
                            for b3 in range(1, 14):
                                w5 = w4 * cnt[b3] / (total - 4)
                                _score(pt0, (bt0 + value(b3)) % 10, 3, w5, acc)
                        else:
                            _score(pt0, bt0, 2, w4, acc)
                    else:                             # Player draws
                        for p3 in range(1, 14):
                            w5 = w4 * cnt[p3] / (total - 4); cnt[p3] -= 1
                            pv = value(p3)
                            pt = (pt0 + pv) % 10
                            if banker_draws(bt0, pv):
                                for b3 in range(1, 14):
                                    w6 = w5 * cnt[b3] / (total - 5)
                                    _score(pt, (bt0 + value(b3)) % 10, 3, w6, acc)
                            else:
                                _score(pt, bt0, 2, w5, acc)
                            cnt[p3] += 1
                    cnt[b2] += 1
                cnt[p2] += 1
            cnt[b1] += 1
        cnt[p1] += 1
    return acc


@njit(cache=True)
def _score(pt, bt, bn, w, acc):
    if bt > pt:
        acc[0] += w
        if bn == 3:
            acc[8] += w
        if bt == 6:
            if bn == 2:
                acc[3] += w
            else:
                acc[4] += w
        if bt == 7 and bn == 3:
            acc[7] += w
    elif pt > bt:
        acc[1] += w
    else:
        acc[2] += w


def exact_summary(n_decks=8):
    a = enumerate_hand(n_decks)
    pB, pP, pT = a[0], a[1], a[2]
    b6_2, b6_3 = a[3], a[4]
    b6 = b6_2 + b6_3
    ppair, bpair, d7 = a[5], a[6], a[7]
    dec = pB + pP
    res = {
        "n_decks": n_decks,
        "P_banker": pB, "P_player": pP, "P_tie": pT,
        "sum_check": pB + pP + pT,
        "P_banker_given_decisive": pB / dec,
        "P_player_given_decisive": pP / dec,
        "P_repeat_iid": (pB / dec) ** 2 + (pP / dec) ** 2,
        "P_banker_win_6_two_card": b6_2, "P_banker_win_6_three_card": b6_3,
        "P_banker_win_6": b6,
        "P_player_pair": ppair, "P_banker_pair": bpair,
        "P_dragon7": d7,
    }
    edge = {}
    edge["banker_5pct_commission"] = 0.95 * pB - pP
    edge["player"] = pP - pB
    edge["tie_8to1"] = 8 * pT - (1 - pT)
    edge["tie_9to1"] = 9 * pT - (1 - pT)
    edge["banker_no_commission_6_pays_half"] = (pB - b6) + 0.5 * b6 - pP
    edge["ez_banker_push_on_dragon7"] = (pB - d7) - pP
    edge["dragon7_40to1"] = 40 * d7 - (1 - d7)
    edge["player_pair_11to1"] = 11 * ppair - (1 - ppair)
    edge["banker_pair_11to1"] = 11 * bpair - (1 - bpair)
    edge["lucky6_12to1_2card_20to1_3card"] = 12 * b6_2 + 20 * b6_3 - (1 - b6)
    edge["lucky6_flat_12to1"] = 12 * b6 - (1 - b6)
    # per-unit EV of the "follow previous result" bet, ties push
    pBd = pB  # previous decisive result was B with prob pB/dec in iid model
    edge["follow_previous_bet_iid"] = (pB / dec) * (0.95 * pB - pP) + (pP / dec) * (pP - pB)
    edge["follow_previous_bet_iid_no_commission"] = (pB / dec) * ((pB - b6) + 0.5 * b6 - pP) + (pP / dec) * (pP - pB)
    res["edge"] = edge
    return res


if __name__ == "__main__":
    r = exact_summary(8)
    print(json.dumps(r, indent=2))
