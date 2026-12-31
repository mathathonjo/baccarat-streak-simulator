"""
程式 5：群集每一行都要 3 個以上，跳 6 次、7 次……到 12 次，哪一種比較準？

先安裝套件（跟程式 2、4 一樣，裝過就不用再裝）：

    python -m pip install numpy numba

再執行：

    python 5_jumps.py            發 2,000 萬靴牌，約 1 到 2 分鐘
    python 5_jumps.py 100        發 1 億靴牌，約 5 到 10 分鐘（README 表格用的）

條件（全部都要符合）：
  1. 群集：緊接在單跳前面的幾行，每一行都有 3 個以上，合計 12 到 24 局。不能有 1 個或 2 個的行。
  2. 單跳：每一行都只有 1 個，中間不能有 2 個的行。剛好幾行，分開來算。
  3. 第一個連：新的一行出現第 2 個，訊號成立，從下一局開始跟著押。
     最多跟 12 局，連輸兩注就停。

「跳幾次」有兩種數法，表格兩種都寫：
  6 行單跳 = 換了 7 次邊（從群集最後一行換到第一個單跳，也算一次）。
"""
import sys
import time

import numpy as np
from numba import njit, prange

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")      # 讓中文在各種電腦都能正常顯示

LOW, HIGH = 5, 12            # 要看幾行單跳到幾行單跳
CHUNKS = 200                 # 分成幾份來跑（改了，牌就會不一樣）


@njit(cache=True)
def jumps(col, n):
    """第 n 行剛變成 2 個時呼叫。群集成立就傳回單跳有幾行，不成立傳回 0。"""
    i = n - 2; s = 0
    while i >= 0 and col[i] == 1:
        s += 1; i -= 1
    beads = 0
    while i >= 0 and col[i] >= 3 and beads + col[i] <= 24:
        beads += col[i]; i -= 1
    return s if beads >= 12 else 0


@njit(cache=True)
def deal(seed, shoes, high):
    """發牌。每種單跳行數記錄：訊號數、有下一局、下一局是連、押注數、輸贏、輸贏平方。"""
    A = np.zeros((high + 1, 6), np.int64)
    state = np.uint64(seed) * np.uint64(0xD1342543DE82EF95)      # 每一份的亂數起點要離得很遠，才不會重疊
    shoe = np.empty(416, np.int64)
    for k in range(416):
        shoe[k] = k % 13 + 1 if k % 13 < 9 else 0      # 10、J、Q、K 都算 0 點
    col = np.zeros(420, np.int64)
    c = np.zeros(6, np.int64)
    for _ in range(shoes):
        pos = 0; skip = -1
        n = 0; last = -1; wait = 0; on = 0; followed = 0; lost = 0
        while True:
            # 需要幾張才抽幾張：每次從剩下的牌裡隨機抽一張
            if 416 - pos <= 14:                         # 剩 14 張以下就換新的一靴
                break
            for k in range(6 if skip == 0 else 1):
                state += np.uint64(0x9E3779B97F4A7C15)
                z = state
                z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
                z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
                z = z ^ (z >> np.uint64(31))
                j = pos + k + np.int64(((z >> np.uint64(32)) * np.uint64(416 - pos - k)) >> np.uint64(32))
                t = shoe[pos + k]; shoe[pos + k] = shoe[j]; shoe[j] = t
                c[k] = shoe[pos + k]
            if skip < 0:                                # 第一張牌決定要先丟掉幾張
                burn = c[0] if c[0] else 10
                pos += 1; skip = burn
                continue
            if skip > 0:
                pos += 1; skip -= 1
                continue
            # 標準補牌規則
            p = (c[0] + c[2]) % 10; b = (c[1] + c[3]) % 10; used = 4
            if p < 8 and b < 8:
                if p <= 5:
                    x = c[4]; used = 5; p = (p + x) % 10
                    if b <= 2:
                        draw = True
                    elif b == 3:
                        draw = x != 8
                    elif b == 4:
                        draw = 2 <= x <= 7
                    elif b == 5:
                        draw = 4 <= x <= 7
                    elif b == 6:
                        draw = x == 6 or x == 7
                    else:
                        draw = False
                else:
                    draw = b <= 5
                if draw:
                    b = (b + c[used]) % 10; used += 1
            pos += used
            r = 0 if b > p else (1 if p > b else 2)     # 0 莊、1 閒、2 和

            if on:                                      # 正在跟押：押上一局那一邊，每注 100
                g = 0 if r == 2 else (-100 if r != last else (95 if last == 0 else 100))
                A[on, 3] += 1; A[on, 4] += g; A[on, 5] += g * g
                followed += 1
                if r != 2:
                    lost = 0 if r == last else lost + 1
                if followed >= 12 or lost >= 2:
                    on = 0
            if r == 2:
                continue
            if wait:
                A[wait, 1] += 1; A[wait, 2] += r == last; wait = 0
            if r == last:
                col[n - 1] += 1
                if col[n - 1] == 2:
                    s = jumps(col, n)
                    if 1 <= s <= high:
                        A[s, 0] += 1; wait = s; on = s; followed = 0; lost = 0
            else:
                col[n] = 1; n += 1; last = r
    return A


@njit(parallel=True, cache=True)
def run(first_seed, chunks, shoes, high):
    A = np.zeros((chunks, high + 1, 6), np.int64)
    for i in prange(chunks):
        A[i] = deal(first_seed + i, shoes, high)
    return A


def show(name, row):
    sig, n, k, bets, m, m2 = (float(x) for x in row)
    if n < 100:
        print(f"{name}：訊號只有 {int(sig)} 次，太少，請多發幾靴")
        return
    ev = m / bets
    ev_margin = 1.96 * ((m2 / bets - ev ** 2) / bets) ** .5
    print(f"{name}：訊號 {int(sig):>9,} 次｜下一局是「連」 {k / n:.2%}（誤差 ±{.98 / n ** .5:.2%}）"
          f"｜每押 100 元平均 {ev:+.2f} 元（誤差 ±{ev_margin:.2f}）")


if __name__ == "__main__":
    # 先用手寫的例子確認條件寫對了
    check = lambda *c: jumps(np.array(c + (2,)), len(c) + 1)
    for k in range(5, 13):
        assert check(3, 4, 3, 3, *(1,) * k) == k
    assert check(3, 4, 3, 3, 1, 1, 1, 2, 1, 1, 1) == 0       # 單跳中間有 2 個的行
    assert check(3, 4, 3, 2, 1, 1, 1, 1, 1, 1) == 0          # 群集最後一行只有 2 個
    assert check(3, 4, 3, 1, 1, 1, 1, 1, 1) == 0             # 群集只有 10 局，不夠 12 局

    M = float(sys.argv[1]) if len(sys.argv) > 1 else 20
    t0 = time.time()
    shoes = max(1, int(M * 1e6 / CHUNKS))
    R = run(77_000_000, CHUNKS, shoes, HIGH).sum(0)
    print(f"\n發了 {shoes * CHUNKS:,} 靴牌（{time.time() - t0:.0f} 秒）")
    print("群集每一行都 3 個以上，單跳中間沒有 2 個的行：\n")
    for k in range(LOW, HIGH + 1):
        show(f"剛好 {k:>2} 行單跳（換 {k + 1:>2} 次邊）", R[k])
    print()
    show("合計：換 6 到 12 次邊（5 到 11 行單跳）", R[5:12].sum(0))
    show("合計：6 到 12 行單跳（換 7 到 13 次邊）", R[6:13].sum(0))
