"""
程式 4：把訊號的條件訂得更嚴格，會不會變準？

先安裝套件（跟程式 2 一樣，裝過就不用再裝）：

    python -m pip install numpy numba

再執行：

    python 4_strict_signal.py          發 200 萬靴，約 1 分鐘
    python 4_strict_signal.py 20       發 2,000 萬靴，約 4 分鐘

用同一批牌，比較四種條件。後面都要接 6 個以上單跳（中間不准夾連），然後出現第一個連：
  1. 前面不管有沒有群集
  2. 群集可以有 2 個圈的行（跟影片一樣的群集條件）
  3. 群集不能有剛好 2 個圈的行，但可以夾單跳
  4. 群集每一行都要 3 個圈以上（最嚴格）
"""
import sys
import time

import numpy as np
from numba import njit, prange

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")      # 讓中文在各種電腦都能正常顯示

NAMES = ["1. 不管有沒有群集", "2. 群集可以有 2 個圈的行", "3. 群集沒有 2 個圈的行", "4. 群集每一行都 3 個圈以上"]


@njit(cache=True)
def kinds(col, n):
    """最後一行剛變成 2 個圈時，檢查四種條件各自成不成立。"""
    ok = np.zeros(4, np.bool_)
    i = n - 2; s = 0
    while i >= 0 and col[i] == 1:
        s += 1; i -= 1
    if s < 6:
        return ok
    ok[0] = True
    # 條件 2：合計 12 到 24 個圈，至少 3 行有 2 個圈以上，而且占一半以上
    j = i; b = 0; lb = 0; lc = 0; two = 0
    while j >= 0 and b + col[j] <= 24:
        b += col[j]
        if col[j] >= 2:
            lb += col[j]; lc += 1
        if col[j] == 2:
            two += 1
        j -= 1
    ok[1] = b >= 12 and lc >= 3 and 2 * lb >= b
    ok[2] = ok[1] and two == 0
    # 條件 4：緊接單跳之前，每一行都有 3 個圈以上，合計 12 到 24 個圈
    j = i; b = 0
    while j >= 0 and col[j] >= 3 and b + col[j] <= 24:
        b += col[j]; j -= 1
    ok[3] = b >= 12
    return ok


@njit(parallel=True, cache=True)
def run(seed, chunks, per):
    A = np.zeros((chunks, 4, 6))      # 訊號數、有下一局、下一局是連、押注數、輸贏、輸贏平方
    for c in prange(chunks):
        np.random.seed(seed + c)
        shoe = np.empty(416, np.int64)
        for k in range(416):
            v = k % 13 + 1
            shoe[k] = v if v < 10 else 0
        col = np.zeros(130, np.int64)
        for _ in range(per):
            for i in range(415, 0, -1):
                j = np.random.randint(0, i + 1)
                t = shoe[i]; shoe[i] = shoe[j]; shoe[j] = t
            pos = 1 + (shoe[0] if shoe[0] else 10)
            n = 0; last = -1
            wait = np.zeros(4, np.bool_); on = np.zeros(4, np.bool_)
            fol = np.zeros(4, np.int64); los = np.zeros(4, np.int64)
            while 416 - pos > 14:
                p = (shoe[pos] + shoe[pos + 2]) % 10; b = (shoe[pos + 1] + shoe[pos + 3]) % 10
                pos += 4
                if p < 8 and b < 8:
                    if p <= 5:
                        x = shoe[pos]; pos += 1; p = (p + x) % 10
                        d = (b <= 2 or (b == 3 and x != 8) or (b == 4 and 2 <= x <= 7)
                             or (b == 5 and 4 <= x <= 7) or (b == 6 and 6 <= x <= 7))
                    else:
                        d = b <= 5
                    if d:
                        b = (b + shoe[pos]) % 10; pos += 1
                r = 0 if b > p else (1 if p > b else 2)
                for v in range(4):
                    if on[v]:
                        g = 0.0 if r == 2 else (-100.0 if r != last else (95.0 if last == 0 else 100.0))
                        A[c, v, 3] += 1; A[c, v, 4] += g; A[c, v, 5] += g * g
                        fol[v] += 1
                        if r != 2:
                            los[v] = 0 if r == last else los[v] + 1
                        if fol[v] >= 12 or los[v] >= 2:
                            on[v] = False
                if r == 2:
                    continue
                for v in range(4):
                    if wait[v]:
                        A[c, v, 1] += 1; A[c, v, 2] += r == last; wait[v] = False
                if r == last:
                    col[n - 1] += 1
                    if col[n - 1] == 2:
                        ok = kinds(col, n)
                        for v in range(4):
                            if ok[v]:
                                A[c, v, 0] += 1; wait[v] = True
                                on[v] = True; fol[v] = 0; los[v] = 0
                else:
                    col[n] = 1; n += 1; last = r
    return A


if __name__ == "__main__":
    # 先用手寫的例子確認條件寫對了
    t = lambda *c: kinds(np.array(c + (2,)), len(c) + 1).tolist()
    one = (1,) * 6
    assert t(3, 2, 4, 2, 3, 3, 2, 3, *one) == [True, True, False, False]     # 影片裡的路單
    assert t(3, 4, 3, 3, *one) == [True, True, True, True]
    assert t(3, 4, 1, 3, 3, *one) == [True, True, True, False]
    assert t(2, 3, 4, 3, 3, *one)[3] and not t(3, 4, 3, *one)[3]
    assert not any(t(3, 4, 3, 3, *one[:5]))
    M = float(sys.argv[1]) if len(sys.argv) > 1 else 2
    t0 = time.time()
    per = int(M * 1e6 / 64)
    A = run(31_000, 64, per).sum(0)
    print(f"\n發了 {per * 64:,} 靴牌（{time.time() - t0:.0f} 秒）\n")
    for name, (sig, n, k, bets, m, m2) in zip(NAMES, A):
        if n < 100:
            print(f"{name}：訊號太少，請多發幾靴\n")
            continue
        rate, margin = k / n, .98 / n ** .5
        ev = m / bets
        ev_margin = 1.96 * ((m2 / bets - ev ** 2) / bets) ** .5
        print(f"{name}\n   訊號 {int(sig):,} 次（平均 {per * 64 / sig:,.0f} 靴一次）\n"
              f"   下一局是「連」：{rate:.2%}（誤差 ±{margin:.2%}）\n"
              f"   跟著押，每 100 元平均輸贏：{ev:+.2f} 元（誤差 ±{ev_margin:.2f}）\n")
