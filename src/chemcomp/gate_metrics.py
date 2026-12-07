"""ゲートの評価関数（M2-10）: 伝達曲線（入力 → 定常の出力）から、ゲートとしての良さを数字にする。

背景は RESEARCH_NOTES.md「M2-10」を参照。入力と出力は**同じ単位**で渡すこと
（光ゲートならどちらも mW/cm²、濃度ゲートならどちらも M）。同じ単位でないと、ゲインと
ノイズマージンは意味を持たない（次の段の入力になるのは、前の段の出力そのものだから）。

指標
- ゲイン       : 傾きの大きさ |dy/dx| の最大値 [−]。1 を超えると、入力の小さな揺れが出力で大きくなる
- ON/OFF 比    : 曲線の範囲での 出力の最大 / 出力の最小 [−]
- しきい値の有無: |dy/dx| > 1 の区間が、曲線の両端に触れずに内側に収まっているか（S字）
- 単位ゲイン点 : |dy/dx| = 1 になる2つの入力 x_low < x_high。電子回路の V_IL / V_IH にあたる
- ノイズマージン: 単位ゲイン点から決まる、「0」と「1」が雑音にどれだけ耐えられるか [入力と同じ単位]

    反転型（NOT）: V_IL = x_low, V_IH = x_high, V_OH = y(x_low), V_OL = y(x_high)
    非反転型（YES）: V_IL = x_low, V_IH = x_high, V_OL = y(x_low), V_OH = y(x_high)
    NM_L = V_IL − V_OL       「0」を出したとき、次の段がまだ「0」と受け取れる余裕
    NM_H = V_OH − V_IH       「1」を出したとき、次の段がまだ「1」と受け取れる余裕

  しきい値がない曲線（単位ゲイン点が2つそろわない）では、ノイズマージンは定義しない（None）。
"""

from dataclasses import dataclass

import numpy as np

UNITY_GAIN = 1.0  # ゲインの境目 [−]


@dataclass(frozen=True)
class GateMetrics:
    max_gain: float  # 最大のゲイン |dy/dx| [−]
    x_at_max_gain: float  # 最大ゲインになる入力 [入力の単位]
    on_off: float  # 出力の最大 / 最小 [−]（最小が 0 なら inf）
    inverting: bool  # 入力が増えると出力が減るか（NOT 型）
    has_threshold: bool  # ゲイン > 1 の区間が曲線の内側に収まっているか（S字）
    v_il: float | None = None  # 単位ゲイン点（小さい方）[入力の単位]
    v_ih: float | None = None  # 単位ゲイン点（大きい方）[入力の単位]
    v_ol: float | None = None  # 「0」の出力 [出力の単位]
    v_oh: float | None = None  # 「1」の出力 [出力の単位]
    nm_low: float | None = None  # ノイズマージン NM_L = V_IL − V_OL
    nm_high: float | None = None  # ノイズマージン NM_H = V_OH − V_IH


def gain_curve(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """各点の傾きの大きさ |dy/dx| [−]（2次精度の差分。両端も2次精度）。"""
    return np.abs(np.gradient(y, x, edge_order=2))


def _crossing(x: np.ndarray, g: np.ndarray, i: int) -> float:
    """g[i] と g[i+1] の間で g = 1 になる x を直線補間で求める。"""
    return float(x[i] + (UNITY_GAIN - g[i]) * (x[i + 1] - x[i]) / (g[i + 1] - g[i]))


def gate_metrics(x: np.ndarray, y: np.ndarray) -> GateMetrics:
    """伝達曲線（x: 入力、昇順 / y: 定常の出力、同じ単位）から指標を計算する。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or x.size < 3:
        raise ValueError("x と y は同じ長さ（3点以上）の1次元配列が必要")
    if np.any(np.diff(x) <= 0):
        raise ValueError("x は狭義の昇順である必要がある")

    g = gain_curve(x, y)
    i_max = int(np.argmax(g))
    y_min, y_max = float(np.min(y)), float(np.max(y))
    on_off = np.inf if y_min <= 0 else y_max / y_min
    inverting = bool(y[-1] < y[0])

    above = g > UNITY_GAIN
    # S字: ゲイン > 1 の点があり、しかも両端の点ではゲイン ≤ 1（区間が内側に収まる）
    has_threshold = bool(above.any() and not above[0] and not above[-1])
    if not has_threshold:
        return GateMetrics(float(g[i_max]), float(x[i_max]), on_off, inverting, False)

    idx = np.flatnonzero(above)
    v_il = _crossing(x, g, idx[0] - 1)  # 下から 1 を超える点
    v_ih = _crossing(x, g, idx[-1])  # 上から 1 を下回る点
    y_at_il, y_at_ih = float(np.interp(v_il, x, y)), float(np.interp(v_ih, x, y))
    if inverting:
        v_oh, v_ol = y_at_il, y_at_ih
    else:
        v_ol, v_oh = y_at_il, y_at_ih
    return GateMetrics(float(g[i_max]), float(x[i_max]), on_off, inverting, True,
                       v_il=v_il, v_ih=v_ih, v_ol=v_ol, v_oh=v_oh,
                       nm_low=v_il - v_ol, nm_high=v_oh - v_ih)
