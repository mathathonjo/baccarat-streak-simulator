"""
影片裡「一千六百萬次」的結果。不用重跑，直接看存檔 counters.npz
（要先安裝套件：python -m pip install numpy numba）：

    python show_result.py

想自己從頭重跑（約 10 分鐘，會得到一樣的數字）：

    python run_experiment.py
"""
import sys

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")      # 讓中文在各種電腦都能正常顯示

D = np.load("counters.npz")
print(f"\n發了 {D['G'][0, 0]:,} 靴，共 {D['G'][0, 1]:,} 局\n")

s = D["SIG_I"][0, 6]                              # 他說的訊號，最後一格是跟押的第幾局
print(f"訊號後第一局：{s[0, 0]:,} 次，其中 {s[0, 1]:,} 次是「連」＝ {s[0, 1] / s[0, 0]:.2%}")
print(f"一直跟 12 局：{s[:, 0].sum():,} 次，押中 {s[:, 1].sum() / s[:, 0].sum():.2%}\n")

print("連跳幾次（換了幾次邊）之後，下一局是「連」的比例：")
for z, (n, k) in enumerate(D["ZR"][0][:13]):
    print(f"   連跳 {z:2d} 次：{k / n:.2%}（{n:,} 次）")
