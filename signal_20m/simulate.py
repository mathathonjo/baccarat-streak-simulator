"""
simulate.py -- the Monte-Carlo kernel.

For every shoe we:
  1. shuffle 8 decks and play the shoe card by card (baccarat.py)  -> source 0 "REAL"
  2. build a CONTROL sequence of the same length where each hand is an
     independent draw with the exact fresh-shoe probabilities (no card removal)
                                                                    -> source 1 "IID"
  3. run the identical big-road signal + betting logic on both (bigroad.py)

Comparing REAL vs IID isolates the (tiny) effect of card removal. Comparing
"after signal" vs "unconditional" tests whether the video's signal predicts
anything.

All counters are accumulated per parallel chunk and summed afterwards.
"""
import numpy as np
from numba import njit, prange

from baccarat import (rng_init, rng_uniform, new_shoe, play_shoe, MAX_HANDS,
                      F_WIN, F_B6, F_PPAIR, F_BPAIR, F_D7, F_PN, F_BN, BANKER, TIE)
from bigroad import is_signal, NV, WINDOW_BETS

# ---- counter layouts -------------------------------------------------------
# G  [chunk, src, NG]
G_SHOES, G_HANDS, G_B, G_P, G_T, G_B6_2, G_B6_3, G_PPAIR, G_BPAIR, G_D7, \
    G_PAIRS, G_REP, G_PREVB, G_PREVB_REP, G_PREVP, G_PREVP_REP, G_CARDS = range(17)
NG = 17
ZMAX = 20            # ZR [chunk, src, Z(0..ZMAX), 2] : trailing-jumps Z before a bead -> (n, 連)
NPOS = 12            # POS[chunk, src, bucket, 4]: hand-index bucket -> (decisive w/ prev, 連, decisive, B)
# SIG_I [chunk, src, v, k, 6]: (n_decisive, hits, pred_B, hits_pred_B, ties, outcome_B)
# SIG_F [chunk, src, v, k, 2]: (profit with 5% comm, profit no-commission table)
# NSIG  [chunk, src, v]
# STR   [chunk, src, v, NS] video money-management session (flat 1 unit):
S_SESS, S_BETS, S_HITS, S_PROF, S_PROF2, S_POS, S_PROFNC, S_TARGET, S_TWOLOSS, S_PROFNC2 = range(10)
NS = 10


@njit(cache=True)
def analyze_shoe(win, b6, n, src, c, G, ZR, POS, SIG_I, SIG_F, NSIG, STR,
                 v_min, v_tol, v_clu, log, log_n):
    """Process one shoe's outcome sequence. win[h] in {0=B,1=P,2=T}."""
    d = np.empty(n, dtype=np.int8)       # decisive results
    r = np.zeros(n, dtype=np.int8)       # 連(1)/跳(0)
    m = 0
    # per-variant window state
    active = np.zeros(NV, dtype=np.int64)
    k = np.zeros(NV, dtype=np.int64)
    closs = np.zeros(NV, dtype=np.int64)
    netw = np.zeros(NV, dtype=np.int64)
    stopped = np.zeros(NV, dtype=np.int64)
    sprof = np.zeros(NV)
    sprofnc = np.zeros(NV)
    sbets = np.zeros(NV, dtype=np.int64)
    shits = np.zeros(NV, dtype=np.int64)
    sreason = np.zeros(NV, dtype=np.int64)    # 1 target reached, 2 two losses

    G[c, src, G_SHOES] += 1
    for h in range(n):
        w = win[h]
        G[c, src, G_HANDS] += 1
        G[c, src, G_B + w] += 1
        bucket = h // 8
        if bucket >= NPOS:
            bucket = NPOS - 1

        # ---- 1. settle open bets on this hand ---------------------------
        for v in range(NV):
            if active[v] == 0:
                continue
            pred = d[m - 1]                      # 見莊打莊 / 見閒打閒
            if w == TIE:
                SIG_I[c, src, v, k[v], 4] += 1   # push
                continue
            hit = 1 if w == pred else 0
            if pred == BANKER:
                pc = 0.95 if hit else -1.0
                pn = (0.5 if b6[h] else 1.0) if hit else -1.0
            else:
                pc = 1.0 if hit else -1.0
                pn = pc
            SIG_I[c, src, v, k[v], 0] += 1
            SIG_I[c, src, v, k[v], 1] += hit
            if pred == BANKER:
                SIG_I[c, src, v, k[v], 2] += 1
                SIG_I[c, src, v, k[v], 3] += hit
            if w == BANKER:
                SIG_I[c, src, v, k[v], 5] += 1
            SIG_F[c, src, v, k[v], 0] += pc
            SIG_F[c, src, v, k[v], 1] += pn
            # video money management: stop at +3 net wins or 2 losses in a row
            if stopped[v] == 0:
                sbets[v] += 1
                shits[v] += hit
                sprof[v] += pc
                sprofnc[v] += pn
                if hit:
                    netw[v] += 1
                    closs[v] = 0
                else:
                    netw[v] -= 1
                    closs[v] += 1
                if netw[v] >= 3:
                    stopped[v] = 1; sreason[v] = 1
                elif closs[v] >= 2:
                    stopped[v] = 1; sreason[v] = 2
            k[v] += 1
            if k[v] == WINDOW_BETS:
                active[v] = 0
                _close_session(c, src, v, STR, sbets, shits, sprof, sprofnc, sreason)
                active[v] = -1                    # bet on this hand -> cannot trigger

        # ---- 2. record the bead ----------------------------------------
        if w != TIE:
            d[m] = w
            if m >= 1:
                rep = 1 if w == d[m - 1] else 0
                r[m] = rep
                G[c, src, G_PAIRS] += 1
                G[c, src, G_REP] += rep
                if d[m - 1] == BANKER:
                    G[c, src, G_PREVB] += 1
                    G[c, src, G_PREVB_REP] += rep
                else:
                    G[c, src, G_PREVP] += 1
                    G[c, src, G_PREVP_REP] += rep
                POS[c, src, bucket, 0] += 1
                POS[c, src, bucket, 1] += rep
                # "分久必合" test: Z = trailing jumps before this bead
                z = 0
                kk = m - 1
                while kk >= 0 and r[kk] == 0:
                    z += 1
                    kk -= 1
                if z > ZMAX:
                    z = ZMAX
                ZR[c, src, z, 0] += 1
                ZR[c, src, z, 1] += rep
            else:
                r[m] = 0
            POS[c, src, bucket, 2] += 1
            if w == BANKER:
                POS[c, src, bucket, 3] += 1
            m += 1
            # ---- 3. look for a new signal on this bead ------------------
            for v in range(NV):
                if active[v] != 0:
                    continue
                if is_signal(r, m - 1, v_min[v], v_tol[v], v_clu[v]):
                    active[v] = 1
                    k[v] = 0
                    closs[v] = 0; netw[v] = 0; stopped[v] = 0
                    sprof[v] = 0.0; sprofnc[v] = 0.0
                    sbets[v] = 0; shits[v] = 0; sreason[v] = 0
                    NSIG[c, src, v] += 1
                    if log_n[v] < log.shape[1]:
                        log[v, log_n[v]] = h
                        log_n[v] += 1
        for v in range(NV):
            if active[v] == -1:
                active[v] = 0
    # shoe ended with windows still open: close them (partial sessions)
    for v in range(NV):
        if active[v] == 1:
            _close_session(c, src, v, STR, sbets, shits, sprof, sprofnc, sreason)


@njit(cache=True)
def _close_session(c, src, v, STR, sbets, shits, sprof, sprofnc, sreason):
    if sbets[v] == 0:
        return
    STR[c, src, v, S_SESS] += 1
    STR[c, src, v, S_BETS] += sbets[v]
    STR[c, src, v, S_HITS] += shits[v]
    STR[c, src, v, S_PROF] += sprof[v]
    STR[c, src, v, S_PROF2] += sprof[v] * sprof[v]
    STR[c, src, v, S_PROFNC] += sprofnc[v]
    STR[c, src, v, S_PROFNC2] += sprofnc[v] * sprofnc[v]
    if sprof[v] > 0:
        STR[c, src, v, S_POS] += 1
    if sreason[v] == 1:
        STR[c, src, v, S_TARGET] += 1
    elif sreason[v] == 2:
        STR[c, src, v, S_TWOLOSS] += 1


@njit(parallel=True, cache=True)
def run_batch(seed, first_shoe, n_shoes, n_chunks, n_decks, cut_from_end, burn,
              extra_hand, probs, v_min, v_tol, v_clu):
    """probs = [P(B, not 6), P(B with 6), P(P), P(T)] for the IID control."""
    G = np.zeros((n_chunks, 2, NG), dtype=np.int64)
    ZR = np.zeros((n_chunks, 2, ZMAX + 1, 2), dtype=np.int64)
    POS = np.zeros((n_chunks, 2, NPOS, 4), dtype=np.int64)
    SIG_I = np.zeros((n_chunks, 2, NV, WINDOW_BETS, 6), dtype=np.int64)
    SIG_F = np.zeros((n_chunks, 2, NV, WINDOW_BETS, 2))
    NSIG = np.zeros((n_chunks, 2, NV), dtype=np.int64)
    STR = np.zeros((n_chunks, 2, NV, NS))
    c1 = probs[0]; c2 = c1 + probs[1]; c3 = c2 + probs[2]
    per = (n_shoes + n_chunks - 1) // n_chunks
    for c in prange(n_chunks):
        hands = np.zeros((MAX_HANDS, 9), dtype=np.int8)
        win = np.empty(MAX_HANDS, dtype=np.int8)
        b6 = np.empty(MAX_HANDS, dtype=np.int8)
        log = np.zeros((NV, 1), dtype=np.int64)
        log_n = np.zeros(NV, dtype=np.int64)
        lo = c * per
        hi = min(n_shoes, lo + per)
        for i in range(lo, hi):
            sidx = first_shoe + i
            s = rng_init(seed, sidx)
            shoe = new_shoe(n_decks, s)
            n = play_shoe(shoe, cut_from_end, burn, extra_hand, hands)
            cards = 0
            for h in range(n):
                win[h] = hands[h, F_WIN]
                b6[h] = hands[h, F_B6]
                G[c, 0, G_PPAIR] += hands[h, F_PPAIR]
                G[c, 0, G_BPAIR] += hands[h, F_BPAIR]
                G[c, 0, G_D7] += hands[h, F_D7]
                if hands[h, F_B6] == 1:
                    if hands[h, F_BN] == 2:
                        G[c, 0, G_B6_2] += 1
                    else:
                        G[c, 0, G_B6_3] += 1
                cards += hands[h, F_PN] + hands[h, F_BN]
            G[c, 0, G_CARDS] += cards
            log_n[:] = 0
            analyze_shoe(win, b6, n, 0, c, G, ZR, POS, SIG_I, SIG_F, NSIG, STR,
                         v_min, v_tol, v_clu, log, log_n)
            # IID control with the same number of hands (independent stream)
            s2 = rng_init(seed ^ 0x5DEECE66D, sidx)
            for h in range(n):
                u = rng_uniform(s2)
                if u < c1:
                    win[h] = 0; b6[h] = 0
                elif u < c2:
                    win[h] = 0; b6[h] = 1
                elif u < c3:
                    win[h] = 1; b6[h] = 0
                else:
                    win[h] = 2; b6[h] = 0
            log_n[:] = 0
            analyze_shoe(win, b6, n, 1, c, G, ZR, POS, SIG_I, SIG_F, NSIG, STR,
                         v_min, v_tol, v_clu, log, log_n)
    return (G.sum(axis=0), ZR.sum(axis=0), POS.sum(axis=0), SIG_I.sum(axis=0),
            SIG_F.sum(axis=0), NSIG.sum(axis=0), STR.sum(axis=0))


def signals_for_shoe(win, b6, v_min, v_tol, v_clu, max_log=16):
    """Python helper: return trigger hand indices per variant for one shoe."""
    G = np.zeros((1, 2, NG), dtype=np.int64)
    ZR = np.zeros((1, 2, ZMAX + 1, 2), dtype=np.int64)
    POS = np.zeros((1, 2, NPOS, 4), dtype=np.int64)
    SIG_I = np.zeros((1, 2, NV, WINDOW_BETS, 6), dtype=np.int64)
    SIG_F = np.zeros((1, 2, NV, WINDOW_BETS, 2))
    NSIG = np.zeros((1, 2, NV), dtype=np.int64)
    STR = np.zeros((1, 2, NV, NS))
    log = np.full((NV, max_log), -1, dtype=np.int64)
    log_n = np.zeros(NV, dtype=np.int64)
    analyze_shoe(win.astype(np.int8), b6.astype(np.int8), len(win), 0, 0, G, ZR, POS,
                 SIG_I, SIG_F, NSIG, STR, v_min, v_tol, v_clu, log, log_n)
    return [log[v, :log_n[v]].tolist() for v in range(NV)], STR[0, 0]
