"""
baccarat.py -- exact card-level Punto Banco simulator (8 decks by default).

Everything here is deliberately simple so a viewer can audit it:

  * A shoe = N decks x 52 cards. Cards are stored as ranks 1..13
    (A=1, 2..9, 10, J=11, Q=12, K=13). Baccarat value = rank if rank<10 else 0.
  * Shuffle = Fisher-Yates with our own seeded PRNG (xoshiro256**, seeded by
    splitmix64). Every shoe i is generated from seed (base_seed, i), so any shoe
    can be reproduced exactly and the parallel run is deterministic.
  * Unbiased random integers in [0, n) via Lemire's rejection method.
  * Deal order P1, B1, P2, B2, then the standard third-card ("tableau") rules.
  * Cut card placed `cut_from_end` cards from the end (default 14). When the cut
    card comes out, the current hand is finished and ONE more hand is dealt
    (the usual Macau / Las Vegas procedure); `extra_hand_after_cut` toggles that.
  * Optional burn: turn the first card, burn that many more (10/J/Q/K = 10).

Per-hand output (see HAND_FIELDS):
  winner (0=Banker, 1=Player, 2=Tie), player total, banker total,
  player #cards, banker #cards, banker-won-with-6 flag, player pair,
  banker pair, "Dragon 7" (Banker wins with a 3-card 7; EZ Baccarat).

Run `python baccarat.py` for a small demo shoe.
"""
import numpy as np
from numba import njit

BANKER, PLAYER, TIE = 0, 1, 2
WIN_CHAR = np.array(["B", "P", "T"])

# column indices of the per-hand output matrix
HAND_FIELDS = ["winner", "p_total", "b_total", "p_cards", "b_cards",
               "banker_win_6", "player_pair", "banker_pair", "dragon7"]
F_WIN, F_PT, F_BT, F_PN, F_BN, F_B6, F_PPAIR, F_BPAIR, F_D7 = range(9)
MAX_HANDS = 120          # an 8-deck shoe never yields more than ~90 hands

U64 = np.uint64
MASK32 = U64(0xFFFFFFFF)


# ----------------------------------------------------------------------------
# PRNG: splitmix64 (seeding) + xoshiro256** (generator)
# ----------------------------------------------------------------------------
@njit(cache=True)
def splitmix64(x):
    z = x + U64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> U64(30))) * U64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> U64(27))) * U64(0x94D049BB133111EB)
    return z ^ (z >> U64(31))


@njit(cache=True)
def rng_init(base_seed, stream):
    """4-word xoshiro state for (base_seed, stream). stream = shoe index."""
    s = np.empty(4, dtype=np.uint64)
    x = splitmix64(U64(base_seed) ^ (U64(stream) * U64(0xD1B54A32D192ED03)))
    for i in range(4):
        x = splitmix64(x + U64(i + 1))
        s[i] = x
    return s


@njit(cache=True)
def _rotl(x, k):
    return (x << U64(k)) | (x >> U64(64 - k))


@njit(cache=True)
def rng_next(s):
    result = _rotl(s[1] * U64(5), 7) * U64(9)
    t = s[1] << U64(17)
    s[2] ^= s[0]
    s[3] ^= s[1]
    s[1] ^= s[2]
    s[0] ^= s[3]
    s[2] ^= t
    s[3] = _rotl(s[3], 45)
    return result


@njit(cache=True)
def rng_below(s, n):
    """Unbiased integer in [0, n), Lemire's method on 32-bit words."""
    n64 = U64(n)
    m = (rng_next(s) >> U64(32)) * n64
    low = m & MASK32
    if low < n64:
        thresh = (U64(0x100000000) - n64) % n64
        while low < thresh:
            m = (rng_next(s) >> U64(32)) * n64
            low = m & MASK32
    return np.int64(m >> U64(32))


@njit(cache=True)
def rng_uniform(s):
    """Uniform double in [0, 1) with 53 random bits."""
    return np.float64(rng_next(s) >> U64(11)) * (1.0 / 9007199254740992.0)


# ----------------------------------------------------------------------------
# Shoe
# ----------------------------------------------------------------------------
@njit(cache=True)
def new_shoe(n_decks, s):
    """Build n_decks x 52 ranks and Fisher-Yates shuffle them."""
    n = 52 * n_decks
    shoe = np.empty(n, dtype=np.int8)
    k = 0
    for _d in range(n_decks):
        for _suit in range(4):
            for r in range(1, 14):
                shoe[k] = r
                k += 1
    for i in range(n - 1, 0, -1):           # Fisher-Yates
        j = rng_below(s, i + 1)
        tmp = shoe[i]
        shoe[i] = shoe[j]
        shoe[j] = tmp
    return shoe


@njit(cache=True)
def value(rank):
    return rank if rank < 10 else 0


# ----------------------------------------------------------------------------
# Third-card rules
# ----------------------------------------------------------------------------
@njit(cache=True)
def banker_draws(b_total, player_third):
    """player_third = -1 if the Player stood with two cards."""
    if player_third < 0:                    # Player stood -> Banker acts like Player
        return b_total <= 5
    if b_total <= 2:
        return True
    if b_total == 3:
        return player_third != 8
    if b_total == 4:
        return 2 <= player_third <= 7
    if b_total == 5:
        return 4 <= player_third <= 7
    if b_total == 6:
        return 6 <= player_third <= 7
    return False                            # 7 stands


@njit(cache=True)
def deal_hand(shoe, pos, out_row):
    """Deal one coup starting at shoe[pos]; fill out_row; return new pos."""
    p1 = shoe[pos]; b1 = shoe[pos + 1]; p2 = shoe[pos + 2]; b2 = shoe[pos + 3]
    pos += 4
    pt = (value(p1) + value(p2)) % 10
    bt = (value(b1) + value(b2)) % 10
    pn = 2; bn = 2
    if pt < 8 and bt < 8:                   # no natural
        p3v = -1
        if pt <= 5:                         # Player draws on 0-5
            p3v = value(shoe[pos]); pos += 1
            pt = (pt + p3v) % 10
            pn = 3
        if banker_draws(bt, p3v):
            bt = (bt + value(shoe[pos])) % 10; pos += 1
            bn = 3
    if bt > pt:
        w = BANKER
    elif pt > bt:
        w = PLAYER
    else:
        w = TIE
    out_row[F_WIN] = w
    out_row[F_PT] = pt
    out_row[F_BT] = bt
    out_row[F_PN] = pn
    out_row[F_BN] = bn
    out_row[F_B6] = 1 if (w == BANKER and bt == 6) else 0
    out_row[F_PPAIR] = 1 if p1 == p2 else 0       # same RANK (K-K yes, 10-K no)
    out_row[F_BPAIR] = 1 if b1 == b2 else 0
    out_row[F_D7] = 1 if (w == BANKER and bt == 7 and bn == 3) else 0
    return pos


@njit(cache=True)
def play_shoe(shoe, cut_from_end, burn, extra_hand_after_cut, out):
    """Play a whole shoe. Returns number of hands written into `out`."""
    n = shoe.shape[0]
    cut_pos = n - cut_from_end              # index of first card behind cut card
    pos = 0
    if burn:
        first = shoe[0]
        pos = 1 + (first if first < 10 else 10)
    h = 0
    while True:
        if pos >= cut_pos:                  # cut card already out before this hand
            break
        pos = deal_hand(shoe, pos, out[h])
        h += 1
        if pos >= cut_pos:                  # cut card came out during this hand
            if extra_hand_after_cut:
                pos = deal_hand(shoe, pos, out[h])
                h += 1
            break
    return h


def simulate_shoe(seed, shoe_index, n_decks=8, cut_from_end=14, burn=False,
                  extra_hand_after_cut=True):
    """Python-friendly wrapper: returns (hands ndarray[n_hands, 9], shoe ranks)."""
    s = rng_init(seed, shoe_index)
    shoe = new_shoe(n_decks, s)
    out = np.zeros((MAX_HANDS, len(HAND_FIELDS)), dtype=np.int8)
    h = play_shoe(shoe, cut_from_end, burn, extra_hand_after_cut, out)
    return out[:h].copy(), shoe


if __name__ == "__main__":
    hands, shoe = simulate_shoe(20261217, 0)
    print(f"{len(hands)} hands in demo shoe")
    print("results:", "".join(WIN_CHAR[hands[:, F_WIN]]))
    for i, row in enumerate(hands[:10]):
        print(i + 1, dict(zip(HAND_FIELDS, row.tolist())))
