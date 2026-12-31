"""
程式 2：電腦玩家照他的規則打 66 天，最後剩多少錢？

先安裝套件（只要做一次）：

    python -m pip install numpy numba

再執行：

    python 2_players.py              2,000 個玩家，約 1 分鐘
    python 2_players.py 100000       10 萬個玩家，跟影片一模一樣，約 5 至 15 分鐘

想改規則，只要改下面「可以自己改的設定」，存檔後再執行一次。
"""
import csv
import sys
import time

import numpy as np
from numba import njit, prange

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")      # 讓中文在各種電腦都能正常顯示

# ───────────── 可以自己改的設定 ─────────────
PLAYERS = 2_000            # 幾個玩家（也可以寫在指令後面）
DAYS = 66                  # 每人打幾天
BANKROLL = 25_000          # 每人本金。改了這個，下面的注碼也要一起改（他教的是本金的 1/83）

BETS = [300]                       # 每注固定 300（影片用的）
#BETS = [100, 215, 440, 890]       # 想試「輸了就加碼」，刪掉這行最前面的 # 號

TAKE_PROFIT = 0.03         # 當天賺 3% 就收工
STOP_LOSS = 0.07           # 當天虧 7% 就收工
MAX_BETS_PER_DAY = 24      # 每天最多押幾注
MAX_SHOES_PER_DAY = 10     # 每天最多打幾靴牌（這是我們加的假設，可以改成 1 試試看）

MIN_JUMPS = 6              # 最少要幾行單跳（每行只有 1 個圈）
NEED_CLUSTER = True        # 前面要不要先有一堆「群集」
MAX_FOLLOW = 12            # 出現訊號後最多跟幾局
STOP_AFTER_LOSSES = 2      # 連輸幾注就停手，等下一個訊號（加碼版會從下一層接著押）

RUN = 0                    # 換一批牌：改成 1、2、3……最多 80。0 是影片用的那一批
# ──────────────────────────────────────────

# 影片用的亂數種子。RUN = 0 而且規則不變，就會得到跟影片一模一樣的數字。
# 每個玩家的每一天各用一個連續的種子，所以換一批牌要跳很遠，才不會重複用到同樣的牌。
SEED = (202_612_170 if len(BETS) == 1 else 209_212_171) + RUN * 50_000_000


@njit(cache=True)
def point(card):
    return card if card < 10 else 0               # 10、J、Q、K 是 0 點


@njit(cache=True)
def is_signal(columns, i, first_ok, min_jumps, need_cluster):
    """跟程式 1 的 is_signal 一樣，由右往左檢查單跳和群集。
    first_ok：上一次押完之後才開始的行，才可以用來找新訊號。"""
    jumps = 0
    spare = True
    while i >= first_ok:
        if columns[i] == 1:
            jumps += 1
        elif columns[i] == 2 and spare and jumps >= 1 and i - 1 >= first_ok and columns[i - 1] == 1:
            jumps -= 1
            spare = False
        else:
            break
        i -= 1
    if jumps < min_jumps:
        return False
    if not need_cluster:
        return True
    circles = 0; long_circles = 0; long_columns = 0
    while i >= first_ok and circles + columns[i] <= 24:
        circles += columns[i]
        if columns[i] >= 2:
            long_circles += columns[i]
            long_columns += 1
        i -= 1
    return circles >= 12 and long_columns >= 3 and long_circles * 2 >= circles


@njit(cache=True)
def one_day(seed, bets, target, stop, max_bets, max_shoes, min_jumps, need_cluster,
            max_follow, stop_after):
    """一個玩家打一天。回傳（當天輸贏, 發了幾局牌, 押了幾注）。"""
    np.random.seed(seed)
    shoe = np.empty(416, np.int64)
    columns = np.empty(130, np.int64)             # 路單每一行有幾個圈
    money = 0.0; hands = 0; n_bets = 0; level = 0
    for _ in range(max_shoes):
        # ── 洗牌：8 副牌，共 416 張 ──
        for k in range(416):
            shoe[k] = k % 13 + 1
        for i in range(415, 0, -1):
            j = np.random.randint(0, i + 1)
            t = shoe[i]; shoe[i] = shoe[j]; shoe[j] = t
        pos = 1 + min(shoe[0], 10)                # 開新靴先翻一張，再照點數棄牌
        n_col = 0; last = -1; first_ok = 0
        betting = False; followed = 0; losses = 0

        while 416 - pos > 14:                     # 剩 14 張以下就換新的一靴
            # ── 發一局牌 ──
            player = (point(shoe[pos]) + point(shoe[pos + 2])) % 10
            banker = (point(shoe[pos + 1]) + point(shoe[pos + 3])) % 10
            pos += 4
            if player < 8 and banker < 8:
                if player <= 5:
                    third = point(shoe[pos]); pos += 1
                    player = (player + third) % 10
                    draw = (banker <= 2 or (banker == 3 and third != 8)
                            or (banker == 4 and 2 <= third <= 7)
                            or (banker == 5 and 4 <= third <= 7)
                            or (banker == 6 and 6 <= third <= 7))
                else:
                    draw = banker <= 5
                if draw:
                    banker = (banker + point(shoe[pos])) % 10; pos += 1
            result = 0 if banker > player else (1 if player > banker else 2)   # 0 莊 1 閒 2 和
            hands += 1

            # ── 有訊號就跟著上一局押 ──
            just_stopped = False
            if betting:
                bet = bets[level]
                n_bets += 1; followed += 1
                if result == last:                # 押中
                    money += 0.95 * bet if last == 0 else bet
                    losses = 0; level = 0
                elif result != 2:                 # 押錯（和局退回，不算輸贏）
                    money -= bet
                    losses += 1
                    level = (level + 1) % len(bets)
                if money >= target or money <= -stop or n_bets >= max_bets:
                    return money, hands, n_bets   # 收工
                if followed >= max_follow or losses >= stop_after:
                    betting = False
                    just_stopped = True

            # ── 把結果畫進路單 ──
            if result != 2:
                if result == last:
                    columns[n_col - 1] += 1
                    if (columns[n_col - 1] == 2 and not betting and not just_stopped
                            and n_col - 1 >= first_ok
                            and is_signal(columns, n_col - 2, first_ok, min_jumps, need_cluster)):
                        betting = True            # 出現訊號，下一局開始押
                        followed = 0; losses = 0
                else:
                    columns[n_col] = 1
                    n_col += 1
                    last = result
            if just_stopped:
                first_ok = n_col
    return money, hands, n_bets


@njit(parallel=True, cache=True)
def play(first, count, days, seed, bankroll, bets, target, stop, max_bets, max_shoes,
         min_jumps, need_cluster, max_follow, stop_after):
    final = np.empty(count); hit = np.zeros(count, np.int64)
    hands = np.zeros(count, np.int64); n_bets = np.zeros(count, np.int64)
    for i in prange(count):
        grow = 1.0
        for d in range(days):
            m, h, b = one_day(seed + (first + i) * days + d, bets, target, stop, max_bets, max_shoes,
                              min_jumps, need_cluster, max_follow, stop_after)
            grow *= 1.0 + m / bankroll            # 注碼按當時本金同比例放大或縮小
            hit[i] += m >= target
            hands[i] += h; n_bets[i] += b
        final[i] = bankroll * grow
    return final, hit, hands, n_bets


def main():
    try:
        players = int(sys.argv[1].replace(",", "")) if len(sys.argv) > 1 else PLAYERS
    except ValueError:
        players = 0
    if players < 1:
        sys.exit("玩家人數要是 1 以上的整數，例如：python 2_players.py 2000")
    if not 0 <= RUN <= 80 or players * DAYS > 50_000_000:
        sys.exit("RUN 要在 0 到 80 之間，而且玩家人數 × 天數不能超過 5,000 萬。")
    bank = float(BANKROLL)
    args = (DAYS, SEED, bank, np.array(BETS, float), round(bank * TAKE_PROFIT, 6), round(bank * STOP_LOSS, 6),
            MAX_BETS_PER_DAY, MAX_SHOES_PER_DAY, MIN_JUMPS, NEED_CLUSTER, MAX_FOLLOW, STOP_AFTER_LOSSES)
    print(f"\n{players:,} 個玩家，每人打 {DAYS} 天，注碼 {BETS}。第一次執行要多等約半分鐘準備。\n")
    if BETS[0] > bank * 0.02:
        print(f"注意：第一注 {BETS[0]} 是本金的 {BETS[0] / bank:.1%}，比他教的 1/83（1.2%）大很多，結果不能跟影片比。\n")
    t0 = time.time()
    parts, step = [], max(200, players // 20)
    for first in range(0, players, step):
        parts.append(play(first, min(step, players - first), *args))
        done = min(first + step, players)
        print(f"\r完成 {done:,} / {players:,}（{time.time() - t0:.0f} 秒）", end="", flush=True)
    final, hit, hands, n_bets = (np.concatenate(x) for x in zip(*parts))

    goal = bank * (1 + TAKE_PROFIT) ** DAYS
    median = float(np.median(final))
    print("\n\n" + "─" * 46)
    print(f"總共發了　　　　：{hands.sum():,} 局牌")
    print(f"平均每天押　　　：{n_bets.sum() / players / DAYS:.1f} 注")
    print(f"平均達標　　　　：{DAYS} 天裡有 {hit.mean():.1f} 天賺到 {TAKE_PROFIT * 100:g}%")
    print(f"站在正中間的人　：{bank:,.0f} → {median:,.0f}（{median - bank:+,.0f}）")
    print(f"虧錢的人　　　　：{(final < bank).mean():.1%}")
    print(f"沒有虧的人　　　：{(final >= bank).mean():.1%}")
    print(f"最好的那個人　　：{final.max():,.0f}")
    print(f"每天達標要有　　：{goal:,.0f}（{goal / bank:.2f} 倍）")
    print(f"翻到這個倍數的人：{int((final >= goal).sum())} 個")
    print("─" * 46)
    print("\n最後剩多少錢（每一格代表約 1% 的玩家）：")
    edges = sorted({0, .4, .6, .8, 1, 1.2, 1.4, 2, goal / bank, float("inf")})
    for lo, hi in zip(edges, edges[1:]):
        share = ((final >= lo * bank) & (final < hi * bank)).mean()
        name = f"{lo * bank:>9,.0f} 以上　　　　" if hi == float("inf") else f"{lo * bank:>9,.0f} 到 {hi * bank:>9,.0f}"
        print(f"{name}｜{'█' * round(share * 100)} {share:.1%}")
    with open("my_result.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["玩家", "最後本金", "達標天數", "押了幾注", "發了幾局牌"])
        for i in range(players):
            w.writerow([i + 1, f"{final[i]:.2f}", hit[i], n_bets[i], hands[i]])
    print("\n每個玩家的結果已存到 my_result.csv，可以用 Excel 打開。")


if __name__ == "__main__":
    main()
