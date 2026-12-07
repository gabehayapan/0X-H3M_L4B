"""ランベルト・ベール則の検算テスト（M2-07）。手計算の例は RESEARCH_NOTES.md「M2-07」と同じ値。"""

import numpy as np
import pytest

from chemcomp.optics import absorbance, transmittance, transmitted_intensity

# 手計算の例の条件（RESEARCH_NOTES.md「M2-07」）
EPS_A = 2.0e3  # プローブ波長での形Aのモル吸光係数 [M⁻¹cm⁻¹]（弱い）
EPS_B = 2.0e4  # プローブ波長での形Bのモル吸光係数 [M⁻¹cm⁻¹]（強い）
CONC_M = 5.0e-5  # 濃度 [M]（50 µM）
PATH_CM = 1.0  # 層の厚さ [cm]


@pytest.mark.parametrize(
    ("p_b", "a_expected", "t_expected"),
    [
        (0.0, 0.10, 0.7943),  # A = 2000 × 5e-5 × 1 = 0.10、T = 10^−0.10
        (0.5, 0.55, 0.2818),  # A = (1000 + 10000) × 5e-5 = 0.55、T = 10^−0.55
        (1.0, 1.00, 0.1000),  # A = 20000 × 5e-5 = 1.00、T = 10^−1.00
    ],
)
def test_hand_calculation_examples(p_b, a_expected, t_expected):
    assert absorbance(EPS_A, EPS_B, p_b, CONC_M, PATH_CM) == pytest.approx(a_expected)
    assert transmittance(EPS_A, EPS_B, p_b, CONC_M, PATH_CM) == pytest.approx(t_expected, abs=1e-4)


def test_absorbance_is_linear_but_transmittance_is_not():
    # 吸光度は p_B の1次式なので、真ん中の値は両端の平均と一致する
    a = absorbance(EPS_A, EPS_B, np.array([0.0, 0.5, 1.0]), CONC_M, PATH_CM)
    assert a[1] == pytest.approx((a[0] + a[2]) / 2)
    # 透過率は指数関数なので、両端の平均（0.447）より小さい
    t = transmittance(EPS_A, EPS_B, np.array([0.0, 0.5, 1.0]), CONC_M, PATH_CM)
    assert t[1] < (t[0] + t[2]) / 2


def test_layers_in_series_multiply_transmittance():
    # 同じ層を2枚重ねる = 厚さ2倍。透過率は1枚の2乗（掛け算）になる
    t1 = transmittance(EPS_A, EPS_B, 0.3, CONC_M, PATH_CM)
    t2 = transmittance(EPS_A, EPS_B, 0.3, CONC_M, 2 * PATH_CM)
    assert t2 == pytest.approx(t1**2)


def test_transmitted_intensity_scales_with_input():
    assert transmitted_intensity(10.0, EPS_A, EPS_B, 1.0, CONC_M, PATH_CM) == pytest.approx(1.0)
    assert transmitted_intensity(0.0, EPS_A, EPS_B, 1.0, CONC_M, PATH_CM) == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"p_b": -0.1},
        {"p_b": 1.1},
        {"concentration_m": -1e-5},
        {"path_cm": 0.0},
    ],
)
def test_invalid_inputs_raise(kwargs):
    args = {"epsilon_a": EPS_A, "epsilon_b": EPS_B, "p_b": 0.5,
            "concentration_m": CONC_M, "path_cm": PATH_CM}
    args.update(kwargs)
    with pytest.raises(ValueError):
        absorbance(**args)
