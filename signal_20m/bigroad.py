"""
bigroad.py -- the video's "大路 / 連跳" entry signal, written out precisely.

Definitions (casino Big Road convention)
---------------------------------------
* Ties are NOT beads: they never start a new column and never count as 連 or 跳.
* d[0], d[1], ...  = the sequence of decisive results (0=Banker, 1=Player) in a shoe.
* r[j] = 1 ("連", repeat) if d[j] == d[j-1], else 0 ("跳", jump).
  r[0] = 0 by convention (the video: 新靴第一手記 0).
* A Big Road column = a maximal run of equal results. r[j]=0 <=> bead j opens a
  new column. "單跳" = a column containing exactly one bead.

Signal (checked at every bead j that is a 連, i.e. r[j] == 1)
---------------------------------------------------------------
JUMP ZONE  -- the beads immediately before bead j:
  strict   : the last Z beads before j are all single-bead columns:
             r[j-1] = r[j-2] = ... = r[j-Z] = 0, and Z >= min_jumps.
             (Bead j then turns the last single column into a column of 2:
              this is "單跳之後第一次出現連".)
  tolerant : the video says 夾雜一兩個單個連也可以, 一個連抵消一個跳.
             Scan backwards from bead j-1 (which must be a 跳). Every 跳 counts +1,
             every isolated 連 counts -1 (at most `max_ones` of them, and never
             two 連 in a row = no column longer than 2). net = 跳 - 連.
             The zone is the backward stretch that maximises net; signal if
             net >= min_jumps.
CLUSTER    -- "前面先有 12-24 個莊閒群集": let s = first bead of the jump zone.
             Look at the (up to) 24 beads just before s. Require at least
             `cluster_min_beads` (12) of them to exist in this shoe and at least
             `cluster_min_repeats` (4) 連 among them (i.e. streaky columns of length
             >= 2 mixed in, not another jump run).

BETTING WINDOW -- after the trigger bead j, bet "same as previous decisive result"
(見莊打莊, 見閒打閒) on each of the next hands until 12 DECISIVE bets have been
settled (ties push and do not count toward the 12) or the shoe ends.
While a window is open no new signal is looked for (non-overlapping sessions).
"""
import numpy as np
from numba import njit

# variant table: name, min_jumps, tolerant(max isolated 連 inside, 0=strict), cluster(0/1)
VARIANTS = [
    ("ANY_REPEAT", 0, 0, 0),   # control: every 連 triggers (no jump requirement at all)
    ("S6",         6, 0, 0),   # >=6 consecutive single jumps, then a 連
    ("S8",         8, 0, 0),   # >=8 consecutive single jumps, then a 連
    ("S10",       10, 0, 0),   # >=10 consecutive single jumps, then a 連 ("越長越好")
    ("T6",         6, 2, 0),   # net >=6 jumps, up to 2 isolated 連 allowed inside
    ("S6_CLUSTER", 6, 0, 1),   # strict 6 jumps + 12-24 bead cluster before
    ("VIDEO",      6, 2, 1),   # MAIN: tolerant net>=6 + cluster (closest to the video)
]
VARIANT_NAMES = [v[0] for v in VARIANTS]
V_MIN = np.array([v[1] for v in VARIANTS], dtype=np.int64)
V_TOL = np.array([v[2] for v in VARIANTS], dtype=np.int64)
V_CLU = np.array([v[3] for v in VARIANTS], dtype=np.int64)
NV = len(VARIANTS)

CLUSTER_WINDOW = 24
CLUSTER_MIN_BEADS = 12
CLUSTER_MIN_REPEATS = 4
WINDOW_BETS = 12


@njit(cache=True)
def trailing_jumps(r, j):
    """Number of consecutive 跳 (r==0) immediately before bead j."""
    z = 0
    k = j - 1
    while k >= 0 and r[k] == 0:
        z += 1
        k -= 1
    return z


@njit(cache=True)
def jump_zone(r, j, max_ones):
    """Return (net_jumps, zone_start_bead) for the zone ending at bead j-1."""
    if j < 1 or r[j - 1] != 0:
        return 0, j
    if max_ones == 0:
        z = trailing_jumps(r, j)
        return z, j - z
    zeros = 0
    ones = 0
    best = 0
    start = j
    k = j - 1
    while k >= 0:
        if r[k] == 0:
            zeros += 1
            net = zeros - ones
            if net > best:           # keep the shortest zone reaching the max
                best = net
                start = k
        else:
            if r[k + 1] == 1:        # two 連 in a row -> column of 3: zone ends
                break
            if ones == max_ones:
                break
            ones += 1
        k -= 1
    return best, start


@njit(cache=True)
def cluster_ok(r, s):
    lo = s - CLUSTER_WINDOW
    if lo < 0:
        lo = 0
    if s - lo < CLUSTER_MIN_BEADS:
        return False
    reps = 0
    for i in range(lo + 1, s):
        reps += r[i]
    return reps >= CLUSTER_MIN_REPEATS


@njit(cache=True)
def is_signal(r, j, v_min, v_tol, v_clu):
    """True if bead j (which must be a 連) triggers the signal for a variant."""
    if r[j] != 1:
        return False
    if v_min == 0 and v_clu == 0:
        return True
    net, s = jump_zone(r, j, v_tol)
    if net < v_min:
        return False
    if v_clu == 1 and not cluster_ok(r, s):
        return False
    return True


# ---------------------------------------------------------------------------
# Pretty printing helpers (pure Python, for the CSV / video visuals)
# ---------------------------------------------------------------------------
def big_road_columns(results):
    """results: string like 'BPPTB...' -> list of columns, ties attached as counts."""
    cols = []
    for ch in results:
        if ch == "T":
            if cols:
                cols[-1][1] += 1      # tie marked on the last bead (green slash)
            continue
        if cols and cols[-1][0][-1] == ch:
            cols[-1][0] += ch
        else:
            cols.append([ch, 0])
    return cols


def big_road_string(results):
    return "|".join(c[0] for c in big_road_columns(results))


def lian_tiao_string(results):
    """連跳 record: 1 = same as previous decisive result, 0 = different (first = 0)."""
    d = [c for c in results if c != "T"]
    return "".join("0" if i == 0 or d[i] != d[i - 1] else "1" for i in range(len(d)))
