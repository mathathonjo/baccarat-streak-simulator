"""
程式 1：他說的訊號，到底準不準？

不用安裝任何套件，直接執行：

    python 1_signal.py

它會一直發牌、畫路單，每次出現他說的訊號，就記下「下一局」是連還是跳。
想改規則，只要改下面「可以自己改的設定」，存檔後再執行一次。
"""
import math
import random
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")      # 讓中文在各種電腦都能正常顯示

# ───────────── 可以自己改的設定 ─────────────
SHOES = 20_000          # 發幾靴牌。越多越準，也越久（2 萬靴約 10 至 30 秒）
MIN_JUMPS = 6           # 最少要幾行單跳（每行只有 1 個圈）。想試「跳越久越準」，可以改成 8 或 10
NEED_CLUSTER = True     # 前面要不要先有一堆「群集」。不要就改成 False
CLUSTER_ONLY_LONG = False   # 改成 True：群集每一行都要 3 個圈以上，2 個也不行（很少見，SHOES 要加到 50 萬）
SHOW_EXAMPLES = 2       # 畫出幾個訊號的路單給你看
SEED = 2026             # 亂數種子。換一個數字，就會發出不同的牌
# ──────────────────────────────────────────

BANKER, PLAYER, TIE = "莊", "閒", "和"


def new_shoe():
    """8 副牌洗勻。A 是 1 點，2 到 9 照牌面，10、J、Q、K 都是 0 點。"""
    cards = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0, 0, 0] * 4 * 8      # 416 張
    random.shuffle(cards)
    return cards


def play_hand(cards):
    """照標準百家樂規則發一局牌，回傳 莊、閒 或 和。"""
    p1, b1, p2, b2 = cards.pop(), cards.pop(), cards.pop(), cards.pop()
    player, banker = (p1 + p2) % 10, (b1 + b2) % 10
    if player < 8 and banker < 8:                 # 有人 8 點或 9 點就不補牌
        if player <= 5:                           # 閒家 0 到 5 點要補一張
            third = cards.pop()
            player = (player + third) % 10
            draw = (banker <= 2
                    or banker == 3 and third != 8
                    or banker == 4 and 2 <= third <= 7
                    or banker == 5 and 4 <= third <= 7
                    or banker == 6 and 6 <= third <= 7)
        else:                                     # 閒家沒補，莊家 0 到 5 點補牌
            draw = banker <= 5
        if draw:
            banker = (banker + cards.pop()) % 10
    return BANKER if banker > player else PLAYER if player > banker else TIE


def is_signal(columns):
    """columns 是路單每一行有幾個圈。最後一行剛剛變成 2 個圈（第一個「連」）時才檢查。

    由右往左看：
      單跳：每行只有 1 個圈，至少要 MIN_JUMPS 行。
            中間可以夾一行 2 個圈的，但要抵銷一個單跳。
      群集：單跳前面緊接的幾行，合計 12 到 24 個圈，
            至少 3 行有 2 個圈以上，而且這些行占一半以上的圈。
    """
    i = len(columns) - 2
    jumps, spare = 0, True
    while i >= 0:
        if columns[i] == 1:
            jumps += 1
        elif columns[i] == 2 and spare and jumps >= 1 and i >= 1 and columns[i - 1] == 1:
            jumps -= 1
            spare = False
        else:
            break
        i -= 1
    if jumps < MIN_JUMPS:
        return False
    if not NEED_CLUSTER:
        return True
    if CLUSTER_ONLY_LONG:
        circles = 0
        while i >= 0 and columns[i] >= 3 and circles + columns[i] <= 24:
            circles += columns[i]
            i -= 1
        return circles >= 12
    circles = long_circles = long_columns = 0
    while i >= 0 and circles + columns[i] <= 24:
        circles += columns[i]
        if columns[i] >= 2:
            long_circles += columns[i]
            long_columns += 1
        i -= 1
    return circles >= 12 and long_columns >= 3 and long_circles * 2 >= circles


def draw_road(columns, last_side, next_result):
    """把路單畫出來。最後一行下面的「？」就是要押的那一局。"""
    other = {BANKER: PLAYER, PLAYER: BANKER}
    start = max(0, len(columns) - 24)
    sides, side = [], last_side
    for _ in columns[start:]:
        sides.append(side)
        side = other[side]
    sides.reverse()
    shown = columns[start:]
    for row in range(max(max(shown), 3)):
        line = []
        for k, (s, n) in enumerate(zip(sides, shown)):
            if row < n:
                line.append(s)
            elif k == len(shown) - 1 and row == n:
                line.append("？")
            else:
                line.append("　")
        print("   " + " ".join(line).rstrip())
    word = "連（贏）" if next_result == last_side else "跳（輸）"
    print(f"   → 跟著押「{last_side}」，下一局開「{next_result}」：{word}\n")


def main():
    random.seed(SEED)
    signals = repeats = 0
    all_hands = all_repeats = bets = 0
    money = 0.0                                  # 每一局都跟上一局押 100 元的總輸贏
    shown = 0
    print(f"\n開始發牌：{SHOES:,} 靴……\n")
    for _ in range(SHOES):
        cards = new_shoe()
        burn = cards.pop()                       # 開新靴先翻一張，再照點數棄牌
        for _ in range(burn if burn else 10):
            cards.pop()
        columns, last, waiting = [], None, False
        while len(cards) > 14:                   # 剩 14 張以下就換新的一靴
            result = play_hand(cards)
            if last:
                bets += 1
            if result == TIE:                    # 和局退回，不畫進路單
                continue
            if last:
                all_hands += 1
                if result == last:
                    all_repeats += 1
                    money += 95 if last == BANKER else 100
                else:
                    money -= 100
            if waiting:                          # 上一局剛出現訊號，現在看結果
                signals += 1
                repeats += result == last
                if shown < SHOW_EXAMPLES:
                    shown += 1
                    print(f"訊號例子 {shown}：")
                    draw_road(columns, last, result)
                waiting = False
            if result == last:
                columns[-1] += 1
                if columns[-1] == 2 and is_signal(columns):
                    waiting = True
            else:
                columns.append(1)
            last = result

    if signals < 30:
        print(f"只出現 {signals} 次訊號，太少了，看不出準不準。請增加 SHOES，或減少 MIN_JUMPS。")
        return
    rate = repeats / signals
    margin = 1 / math.sqrt(signals)              # 95% 的誤差範圍
    print("─" * 46)
    print(f"訊號出現次數　　　：{signals:,} 次（平均 {SHOES / signals:.1f} 靴一次）")
    print(f"訊號後下一局是「連」：{repeats:,} 次，{rate:.2%}")
    print(f"純靠運氣的正常範圍：{.5 - margin:.2%} 到 {.5 + margin:.2%}")
    print(f"不看訊號，每局都跟：{all_repeats / all_hands:.2%}（{all_hands:,} 局）")
    print(f"每押 100 元平均輸贏：{money / bets:+.2f} 元")
    print("─" * 46)
    if abs(rate - .5) <= margin:
        print("結果：看訊號跟不看訊號一樣，都像丟硬幣。")
    else:
        print("結果：這次超出正常範圍。每 20 次大約會碰上 1 次，\n"
              "　　　請把 SHOES 加大，或換一個 SEED 再試。")


if __name__ == "__main__":
    main()
