"""ゲートの評価関数（M2-10）の検算テスト。答えが紙で分かる曲線を使う。"""

import numpy as np
import pytest
from scipy.optimize import brentq

from chemcomp.gate_metrics import gate_metrics
from chemcomp.hill import hill_activation, hill_repression, max_slope


def test_straight_line_gain_and_on_off():
    # y = 2 − 0.5x（x: 0〜2）: 傾きはどこでも 0.5、出力は 2 → 1 で ON/OFF = 2
    x = np.linspace(0.0, 2.0, 101)
    m = gate_metrics(x, 2.0 - 0.5 * x)
    assert m.max_gain == pytest.approx(0.5)
    assert m.on_off == pytest.approx(2.0)
    assert m.inverting
    assert not m.has_threshold and m.nm_low is None


def test_steep_line_has_gain_but_no_threshold():
    # 傾き 3 の直線: ゲインはあるが、区間が両端まで続くので S字ではない
    x = np.linspace(0.0, 1.0, 51)
    m = gate_metrics(x, 3.0 * x + 0.1)
    assert m.max_gain == pytest.approx(3.0)
    assert not m.inverting
    assert not m.has_threshold


@pytest.mark.parametrize("n", [2.0, 4.0, 6.0])
def test_hill_max_gain_matches_analytic(n):
    # K = 1・最大値 1 にそろえたヒル式の最大の傾きは hill.max_slope(n)（M2-06 の解析解）
    x = np.linspace(0.0, 4.0, 8001)
    m = gate_metrics(x, hill_repression(x, 1.0, n))
    assert m.max_gain == pytest.approx(max_slope(n), rel=1e-4)
    u_star = ((n - 1.0) / (n + 1.0)) ** (1.0 / n)  # 最大の傾きになる入力
    assert m.x_at_max_gain == pytest.approx(u_star, abs=1e-3)


def test_hill_n4_unity_gain_points_and_noise_margins():
    # 抑制型ヒル式 n = 4, K = 1: |dy/dx| = 4x³/(1+x⁴)² = 1 の2つの解を brentq で独立に求める
    n = 4.0
    slope_minus_1 = lambda u: n * u ** (n - 1) / (1 + u**n) ** 2 - 1.0  # noqa: E731
    u_star = ((n - 1.0) / (n + 1.0)) ** (1.0 / n)
    x_low, x_high = brentq(slope_minus_1, 0.1, u_star), brentq(slope_minus_1, u_star, 4.0)

    x = np.linspace(0.0, 4.0, 8001)
    m = gate_metrics(x, hill_repression(x, 1.0, n))
    assert m.has_threshold and m.inverting
    assert m.v_il == pytest.approx(x_low, abs=1e-3)
    assert m.v_ih == pytest.approx(x_high, abs=1e-3)
    # NOT 型: V_OH = y(V_IL), V_OL = y(V_IH)
    y = lambda u: 1.0 / (1.0 + u**n)  # noqa: E731
    assert m.v_oh == pytest.approx(y(x_low), abs=1e-3)
    assert m.v_ol == pytest.approx(y(x_high), abs=1e-3)
    assert m.nm_low == pytest.approx(x_low - y(x_high), abs=2e-3)
    assert m.nm_high == pytest.approx(y(x_low) - x_high, abs=2e-3)


def test_buffer_assigns_output_levels_the_other_way():
    # 非反転型（YES）では V_OL = y(V_IL), V_OH = y(V_IH)
    x = np.linspace(0.0, 4.0, 8001)
    m = gate_metrics(x, hill_activation(x, 1.0, 4.0))
    assert not m.inverting and m.has_threshold
    assert m.v_ol < m.v_oh
    assert m.v_ol == pytest.approx(float(hill_activation(m.v_il, 1.0, 4.0)), abs=1e-3)


def test_hill_n1_has_no_gain():
    # n = 1 の最大の傾きは 1（x = 0）。ゲイン > 1 の区間がないので、しきい値なし
    x = np.linspace(0.0, 4.0, 4001)
    m = gate_metrics(x, hill_repression(x, 1.0, 1.0))
    assert m.max_gain == pytest.approx(1.0, rel=1e-3)
    assert m.x_at_max_gain == pytest.approx(0.0)
    assert not m.has_threshold


def test_optical_not_estimate_is_steepest_at_zero():
    # M2-01 の光 NOT の式 10^(−D r/(1+r)): 傾きは r = 0 で最大 ln(10)·D、しきい値なし
    from chemcomp.components.optical_gate import not_estimate
    r = np.linspace(0.0, 10.0, 20001)
    m = gate_metrics(r, not_estimate(r, 2.0, 1.0))
    assert m.max_gain == pytest.approx(np.log(10.0) * 2.0, rel=1e-3)
    assert m.x_at_max_gain == 0.0
    assert m.inverting and not m.has_threshold
    assert m.on_off == pytest.approx(10.0 ** (2.0 * 10.0 / 11.0), rel=1e-6)


def test_input_validation():
    with pytest.raises(ValueError):
        gate_metrics(np.array([0.0, 2.0, 1.0]), np.array([1.0, 0.5, 0.2]))  # 昇順でない
    with pytest.raises(ValueError):
        gate_metrics(np.array([0.0, 1.0]), np.array([1.0, 0.5]))  # 点が少なすぎる
