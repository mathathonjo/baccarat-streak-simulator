"""
程式 3：97% 錯在哪？輸了加碼會怎樣？哪一注最傷？

不用安裝任何套件，直接執行（約 10 秒）：

    python 3_math.py

這個程式不靠抽樣，是把所有可能都算進去，所以沒有運氣成分。
"""
from fractions import Fraction
from math import comb
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")      # 讓中文在各種電腦都能正常顯示

# ───────────── 可以自己改的設定 ─────────────
BANKROLL = 10_000                # 帶去的本金
TARGET = 300                     # 贏多少就走
STOP = 700                       # 輸多少就走
BET = 120                        # 每注多少（他教的是本金的 1/83，約 120）。小於 50 會算很久
LADDER = [100, 215, 440, 890]    # 輸了就加碼，每一注多少
# ──────────────────────────────────────────


def banker_draws(banker, third):
    """莊家要不要補牌。third 是閒家補的那張，沒補就是 None。"""
    if third is None:
        return banker <= 5
    return (banker <= 2
            or banker == 3 and third != 8
            or banker == 4 and 2 <= third <= 7
            or banker == 5 and 4 <= third <= 7
            or banker == 6 and 6 <= third <= 7)


def exact_odds():
    """把 8 副牌所有發牌組合算一遍，得到每種結果的精確機率。"""
    shoe = [128] + [32] * 9                       # 0 點 128 張，1 到 9 點各 32 張
    two = [(a, b) for a in range(10) for b in range(a, 10)]
    p = dict.fromkeys(("莊", "閒", "和", "莊6點兩張", "莊6點三張", "莊7點三張"), Fraction(0))

    def ways(cards, a, b):
        return comb(cards[a], 2) if a == b else cards[a] * cards[b]

    def add(player, banker, n_cards, chance):
        who = "莊" if banker > player else "閒" if player > banker else "和"
        p[who] += chance
        if who == "莊" and banker == 6:
            p["莊6點兩張" if n_cards == 2 else "莊6點三張"] += chance
        if who == "莊" and banker == 7 and n_cards == 3:
            p["莊7點三張"] += chance

    total = comb(416, 2) * comb(414, 2)
    for a in two:
        s1 = shoe[:]
        w1 = ways(s1, *a); s1[a[0]] -= 1; s1[a[1]] -= 1
        for b in two:
            s2 = s1[:]
            w2 = ways(s2, *b); s2[b[0]] -= 1; s2[b[1]] -= 1
            chance = Fraction(w1 * w2, total)
            pt, bt = sum(a) % 10, sum(b) % 10
            if pt >= 8 or bt >= 8:
                add(pt, bt, 2, chance)
            elif pt >= 6:
                if banker_draws(bt, None):
                    for x in range(10):
                        add(pt, (bt + x) % 10, 3, chance * Fraction(s2[x], 412))
                else:
                    add(pt, bt, 2, chance)
            else:
                for x in range(10):
                    c = chance * Fraction(s2[x], 412)
                    if banker_draws(bt, x):
                        for y in range(10):
                            add((pt + x) % 10, (bt + y) % 10, 3, c * Fraction(s2[y] - (x == y), 411))
                    else:
                        add((pt + x) % 10, bt, 2, c)
    p["對子"] = Fraction(13 * comb(32, 2), comb(416, 2))
    return {k: float(v) for k, v in p.items()}


def chance_to_target(bet, target, stop, banker_share, banker_pay, precision=1e-12):
    """每一局都跟上一局押，先贏到 target（而不是先輸到 stop）的機率。"""
    q = {"莊": banker_share, "閒": 1 - banker_share}
    alive = {(0.0, side): q[side] for side in q}
    win = 0.0
    while sum(alive.values()) > precision:
        nxt = {}
        for (money, side), w in alive.items():
            for result in q:
                if result == side:
                    m = round(money + bet * (banker_pay if side == "莊" else 1), 6)
                else:
                    m = money - bet
                if m >= target:
                    win += w * q[result]
                elif m > -stop:
                    nxt[m, result] = nxt.get((m, result), 0) + w * q[result]
        alive = nxt
    return win


def ladder(banker_share, always_banker):
    """回傳（全部輸掉的機率, 中一注時平均賺多少）。"""
    q = {"莊": banker_share, "閒": 1 - banker_share}
    other = {"莊": "閒", "閒": "莊"}
    bust = won = amount = 0.0
    for first in (["莊"] if always_banker else q):
        side, lost, chance = first, 0, 1.0 if always_banker else q[first]
        for bet in LADDER:
            won += chance * q[side]
            amount += chance * q[side] * (bet * (.95 if side == "莊" else 1) - lost)
            chance *= q[other[side]]
            lost += bet
            if not always_banker:
                side = other[side]                # 輸了代表開另一邊，下一注就跟那邊
        bust += chance
    return bust, amount / won


def main():
    p = exact_odds()
    share = p["莊"] / (p["莊"] + p["閒"])          # 扣掉和局後，開莊的比例
    banker = .95 * p["莊"] - p["閒"]
    player = p["閒"] - p["莊"]

    print("\n【一】每押 100 元，長期平均虧多少")
    for name, ev in [("押莊", banker), ("押閒", player), ("跟上一局押", share * banker + (1 - share) * player),
                     ("龍七（賠 40）", 41 * p["莊7點三張"] - 1), ("對子（賠 11）", 12 * p["對子"] - 1),
                     ("和局（賠 8）", 9 * p["和"] - 1),
                     ("幸運六（賠 12／20）", 13 * p["莊6點兩張"] + 21 * p["莊6點三張"] - 1)]:
        print(f"   {-100 * ev:6.2f} 元　{name}")

    print(f"\n【二】帶 {BANKROLL:,} 元，贏到 {TARGET} 就走，成功機會多少")
    print(f"   {BANKROLL / (BANKROLL + TARGET):6.1%}　他的算法：公平遊戲，沒贏到就打到輸光")
    print(f"   {STOP / (STOP + TARGET):6.1%}　改成輸 {STOP} 就收手（賭場還是不抽成）")
    print(f"   {chance_to_target(BET, TARGET, STOP, share, .95):6.1%}　再加上賭場抽成，每注 {BET}，跟上一局押，不限時間")
    print(f"   {STOP / (STOP + TARGET):6.1%}　要贏到這麼多天，才剛好打平")

    print(f"\n【三】輸了就加碼 {LADDER}")
    print(f"   全部輸掉一次虧 {sum(LADDER):,} 元")
    for name, only_banker in (("每一注都押莊", True), ("每一注都跟上一局", False)):
        bust, average = ladder(share, only_banker)
        print(f"   {name}：平均每 {1 / bust:.1f} 輪全輸一次，其他輪平均賺 {average:.0f} 元，"
              f"每輪平均 {(1 - bust) * average - bust * sum(LADDER):+.2f} 元")

    print(f"\n【四】每天賺 3%，連續 66 天：1.03 的 66 次方 = {1.03 ** 66:.2f} 倍")
    print("   算術沒錯，問題是沒有人能每天都賺 3%。請看程式 2。\n")


if __name__ == "__main__":
    main()
