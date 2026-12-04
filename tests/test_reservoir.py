"""化学リザバー計算（C-01）の検算テスト。"""

import numpy as np
import pytest

from chemcomp.crn import CRN, reaction
from chemcomp.reservoir import CSTR, fit_readout, nrmse, random_crn, run_reservoir


def test_random_crn_is_reproducible_and_connected():
    a = random_crn(6, 4, np.random.default_rng(0))
    b = random_crn(6, 4, np.random.default_rng(0))
    assert [str(r) for r in a.reactions] == [str(r) for r in b.reactions]  # 同じシードなら同じネットワーク
    assert len(a.reactions) == 5 + 4  # つながり用 (n−1) 本 + 2次反応
    # つながり用の1次反応で、X1〜X5 のそれぞれが生成物として1回ずつ現れる
    uni_products = sorted(next(iter(r.products)) for r in a.reactions if r.label == "uni")
    assert uni_products == [f"X{i}" for i in range(1, 6)]


def test_cstr_without_fast_reactions_relaxes_to_feed():
    # 反応がほぼない槽: X0 は c(t) = c_feed·(1 − e^(−D t)) で流れ込んだ濃度に近づく（解析解）
    crn = CRN([reaction("X0 -> X1", k=1e-12)])
    cstr = CSTR(dilution_per_s=0.1, feed_conc_m=1e-3, step_s=10.0)
    states = run_reservoir(crn, cstr, np.array([1.0, 1.0]))
    expected = 1e-3 * (1 - np.exp(-0.1 * np.array([10.0, 20.0])))
    assert states[:, 0] == pytest.approx(expected, rel=1e-4)


def test_zero_input_keeps_tank_empty():
    crn = random_crn(4, 3, np.random.default_rng(1))
    states = run_reservoir(crn, CSTR(0.1, 1e-3, 5.0), np.zeros(3))
    assert np.allclose(states, 0.0)


def test_readout_recovers_linear_map():
    # y = 2·x1 − 3·x2 + 0.5 は線形なので、ほぼ完璧に当てられる
    rng = np.random.default_rng(2)
    x = rng.uniform(size=(100, 2))
    y = 2 * x[:, 0] - 3 * x[:, 1] + 0.5
    readout = fit_readout(x, y, ridge=1e-9)
    assert nrmse(y, readout.predict(x)) < 1e-6


def test_nrmse_reference_points():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    assert nrmse(y, y) == 0.0
    assert nrmse(y, np.full(4, y.mean())) == pytest.approx(1.0)  # 平均値を答えるだけなら 1
