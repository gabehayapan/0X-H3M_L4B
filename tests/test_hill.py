"""ヒル式の検算テスト（紙で答えが分かるケース）。"""

import numpy as np
import pytest

from chemcomp.crn import CRN, reaction
from chemcomp.crn_sim import simulate
from chemcomp.hill import binding_k_half, hill_activation, hill_repression, max_slope, switch_ratio


def test_half_response_at_k():
    # x = K では n によらず出力はちょうど半分
    for n in (1, 2, 4, 8):
        assert hill_activation(1e-3, 1e-3, n) == pytest.approx(0.5)


def test_repression_is_complement():
    x = np.logspace(-5, -1, 20)
    assert hill_activation(x, 1e-3, 3) + hill_repression(x, 1e-3, 3) == pytest.approx(np.ones_like(x))


def test_switch_ratio_known_values():
    # 10% → 90% に必要な入力の倍率は 81^(1/n)
    assert switch_ratio(1) == pytest.approx(81.0)
    assert switch_ratio(2) == pytest.approx(9.0)
    assert switch_ratio(4) == pytest.approx(3.0)


def test_switch_ratio_matches_curve():
    # 定義どおり: x_low で 10%、x_low × 比 で 90% になる
    n, k = 2.0, 1e-3
    x_low = k * (0.1 / 0.9) ** (1 / n)
    assert hill_activation(x_low, k, n) == pytest.approx(0.1)
    assert hill_activation(x_low * switch_ratio(n), k, n) == pytest.approx(0.9)


def test_max_slope_known_values():
    assert max_slope(1) == pytest.approx(1.0)  # x/(1+x) の x=0 での傾き
    assert max_slope(2) == pytest.approx(3 * np.sqrt(3) / 8)  # ≈ 0.650
    # 数値微分の最大値とも一致する
    u = np.linspace(0, 5, 200001)
    f = hill_activation(u, 1.0, 6)
    assert max_slope(6) == pytest.approx(np.max(np.gradient(f, u)), rel=1e-4)


def test_cooperative_binding_crn_gives_hill_n2():
    # 2X + G ⇄ G* を CRN で解いた定常状態が、K = √(K_d) の n=2 ヒル式と一致する
    k_on, k_off = 1.0e6, 1.0  # [/M²/s], [/s]  → K_d = 1e-6 M², K = 1e-3 M
    k_half = binding_k_half(k_on, k_off, n=2)
    assert k_half == pytest.approx(1e-3)
    crn = CRN([reaction("2X + G -> Gs", k=k_on), reaction("Gs -> 2X + G", k=k_off)])
    g_total = 1e-7  # G は X より十分少なくして、X がほとんど減らないようにする [M]
    for x in (3e-4, 1e-3, 3e-3):
        final = simulate(crn, dict(X=x, G=g_total), t_end_s=50.0).final()
        assert final["Gs"] / g_total == pytest.approx(hill_activation(x, k_half, 2), rel=1e-3)
