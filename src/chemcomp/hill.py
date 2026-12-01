"""ヒル式: 協同的な結合が作る「S字の応答」（M2-06）。

背景は RESEARCH_NOTES.md「M2-06」を参照。

    活性化: f(x) = x^n / (K^n + x^n)        （x が増えると 0 → 1）
    抑制  : g(x) = 1 − f(x) = K^n / (K^n + x^n)

- x : 入力の濃度 [M]
- K : 応答がちょうど半分になる入力濃度 [M]（しきい値）
- n : ヒル係数 [−]。n が大きいほど S字が急になり、0 と 1 がはっきり分かれる

協同的な結合 nX + G ⇄ G*（速い平衡、X は G より十分多い）からは
    [G*] / [G]_total = x^n / (K_d + x^n),   K_d = k_off / k_on  [M^n]
が出てくるので、K = K_d^(1/n) のヒル式と同じ形になる。
"""

import numpy as np


def hill_activation(x: np.ndarray | float, k_half: float, n: float) -> np.ndarray | float:
    """活性化型のヒル式 f(x) [−]（0〜1）。"""
    x = np.asarray(x, dtype=float)
    if np.any(x < 0) or k_half <= 0 or n <= 0:
        raise ValueError("x ≥ 0, K > 0, n > 0 が必要")
    r = (x / k_half) ** n  # (x/K)^n [−]
    return r / (1.0 + r)


def hill_repression(x: np.ndarray | float, k_half: float, n: float) -> np.ndarray | float:
    """抑制型のヒル式 g(x) = 1 − f(x) [−]。NOT ゲートの材料（M2-08）。"""
    return 1.0 - hill_activation(x, k_half, n)


def switch_ratio(n: float, low: float = 0.1, high: float = 0.9) -> float:
    """出力を low → high に上げるのに、入力を何倍にすればよいか [−]。

    f(x) = y を x について解くと x = K·(y/(1−y))^(1/n)。比をとると K は消えて
        x_high / x_low = [ (high/(1−high)) · ((1−low)/low) ]^(1/n)
    10% → 90% なら 81^(1/n)（n=1 で 81倍、n=2 で 9倍、n=4 で 3倍）。
    """
    if not (0.0 < low < high < 1.0) or n <= 0:
        raise ValueError("0 < low < high < 1, n > 0 が必要")
    return float(((high / (1.0 - high)) * ((1.0 - low) / low)) ** (1.0 / n))


def max_slope(n: float) -> float:
    """入力を K で、出力を最大値で割ってそろえたときの、S字の最大の傾き df/d(x/K) [−]。

    n = 1 では x = 0 で最大（傾き 1）。n > 1 では u* = ((n−1)/(n+1))^(1/n) で最大になり
        傾き = n·u*^(n−1) / (1 + u*^n)^2
    この値が 1 を超えると「入力の小さな変化が出力で大きくなる」= ゲインがある（M2-09 で使う）。
    """
    if n < 1:
        raise ValueError("n ≥ 1 のみ対応（n < 1 では x → 0 で傾きが無限大になる）")
    if n == 1:
        return 1.0
    u = ((n - 1.0) / (n + 1.0)) ** (1.0 / n)
    return float(n * u ** (n - 1.0) / (1.0 + u**n) ** 2)


def binding_k_half(k_on: float, k_off: float, n: int) -> float:
    """協同的な結合 nX + G ⇄ G* の速度定数から、ヒル式のしきい値 K [M] を求める。

    k_on [/M^n/s], k_off [/s] → K_d = k_off / k_on [M^n] → K = K_d^(1/n) [M]
    """
    if k_on <= 0 or k_off <= 0 or n < 1:
        raise ValueError("k_on > 0, k_off > 0, n ≥ 1 が必要")
    return float((k_off / k_on) ** (1.0 / n))
