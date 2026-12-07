"""ランベルト・ベール則: 分子スイッチの層を光が通り抜ける割合（M2-07）。

背景と手計算の例は RESEARCH_NOTES.md「M2-07」を参照。

層の中の分子のうち、割合 p_B が形B、残り (1 − p_B) が形A のとき（薄い層: p_B は層の中で一様と近似）

    吸光度 A = (ε_A·(1 − p_B) + ε_B·p_B) · c · l          [−]
    透過率 T = 10^(−A)                                    [−]（0〜1）

- ε_A, ε_B : その波長での形A・形Bのモル吸光係数 [M⁻¹cm⁻¹]
- c        : 分子スイッチの濃度（形A＋形B の合計）[M]
- l        : 層の厚さ（光の通り道の長さ）[cm]

ポイント: 足し算になるのは「吸光度」で、透過率ではない。
- 形Aと形Bが混ざっていると、吸光度は割合に比例して足し合わされる（A は p_B の1次式）
- 層を直列に重ねると、吸光度が足され、透過率は掛け算になる: T_total = T₁ × T₂（光の AND の元になる）
"""

import numpy as np


def absorbance(epsilon_a: float, epsilon_b: float, p_b: np.ndarray | float,
               concentration_m: float, path_cm: float) -> np.ndarray | float:
    """層の吸光度 A [−]（常用対数の吸光度）。"""
    p_b = np.asarray(p_b, dtype=float)
    if np.any((p_b < 0.0) | (p_b > 1.0)):
        raise ValueError("p_B は 0〜1 の範囲が必要")
    if epsilon_a < 0 or epsilon_b < 0 or concentration_m < 0 or path_cm <= 0:
        raise ValueError("ε ≥ 0, c ≥ 0, l > 0 が必要")
    epsilon_mix = epsilon_a * (1.0 - p_b) + epsilon_b * p_b  # 混合物の実効モル吸光係数 [M⁻¹cm⁻¹]
    return epsilon_mix * concentration_m * path_cm


def transmittance(epsilon_a: float, epsilon_b: float, p_b: np.ndarray | float,
                  concentration_m: float, path_cm: float) -> np.ndarray | float:
    """層の透過率 T = 10^(−A) [−]。入ってきた光のうち、通り抜ける割合。"""
    return 10.0 ** (-absorbance(epsilon_a, epsilon_b, p_b, concentration_m, path_cm))


def transmitted_intensity(intensity_in: float, epsilon_a: float, epsilon_b: float,
                          p_b: np.ndarray | float, concentration_m: float,
                          path_cm: float) -> np.ndarray | float:
    """通り抜けた光の強さ（入射光と同じ単位、例: mW/cm²）。ゲートの「出力」になる量。"""
    if intensity_in < 0:
        raise ValueError("光の強さは 0 以上が必要")
    return intensity_in * transmittance(epsilon_a, epsilon_b, p_b, concentration_m, path_cm)
