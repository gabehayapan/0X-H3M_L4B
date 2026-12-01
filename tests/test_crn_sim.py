"""CRN シミュレータの検算テスト（M2-05）。保存量と、紙で答えが分かるケースを使う。"""

import numpy as np
import pytest

from chemcomp.crn import CRN, reaction
from chemcomp.crn_sim import conserved_quantities, simulate


def test_binding_conserves_parts():
    # A + B ⇄ C: [A] + [C]（A の総量）と [B] + [C]（B の総量）は一定
    crn = CRN([reaction("A + B -> C", k=1.0e3), reaction("C -> A + B", k=0.1)])
    res = simulate(crn, {"A": 1e-3, "B": 5e-4}, t_end_s=50.0)
    np.testing.assert_allclose(res.of("A") + res.of("C"), 1e-3, rtol=1e-6)
    np.testing.assert_allclose(res.of("B") + res.of("C"), 5e-4, rtol=1e-6)


def test_dimerization_conserves_atoms():
    # 2A ⇄ A2: A 原子の総数 [A] + 2[A2] は一定（係数 2 を忘れると保存しない）
    crn = CRN([reaction("2A -> A2", k=1.0e3), reaction("A2 -> 2A", k=0.05)])
    res = simulate(crn, {"A": 1e-3}, t_end_s=100.0)
    np.testing.assert_allclose(res.of("A") + 2 * res.of("A2"), 1e-3, rtol=1e-6)
    assert res.of("A2")[-1] > 0  # 実際に反応が進んでいる


def test_conserved_quantities_hold_along_trajectory():
    # null_space で求めた全ての保存量 w について、w·c(t) が t によらず一定
    crn = CRN([reaction("A + B -> C", k=1.0e3), reaction("C -> A + B", k=0.1),
               reaction("C -> D", k=0.02)])
    w = conserved_quantities(crn)
    assert w.shape == (2, 4)  # 化学種4・独立な反応2 → 保存量は 4 − 2 = 2 個
    res = simulate(crn, {"A": 1e-3, "B": 2e-3}, t_end_s=200.0)
    totals = w @ res.conc  # 形: 保存量の数 × 時刻の数
    np.testing.assert_allclose(totals, totals[:, :1] * np.ones_like(totals), atol=1e-12)


def test_open_system_has_no_conservation():
    # 供給 ∅ → X と分解 X → ∅ があると、X の量は保存しない
    crn = CRN([reaction("-> X", k=1e-6), reaction("X -> ", k=1e-2)])
    assert conserved_quantities(crn).shape == (0, 1)
    res = simulate(crn, {}, t_end_s=1000.0)
    # 定常状態 [X] = 供給 / 分解 = 1e-6 / 1e-2 = 1e-4 M（1000 s = 時定数 100 s の10倍）
    assert res.final()["X"] == pytest.approx(1e-4, rel=1e-3)


def test_first_order_matches_analytic():
    # A → B: [A](t) = [A]0·exp(−k t)
    crn = CRN([reaction("A -> B", k=0.1)])
    t = np.linspace(0.0, 30.0, 31)
    res = simulate(crn, {"A": 1e-3}, t_end_s=30.0, t_eval=t)
    np.testing.assert_allclose(res.t, t)
    np.testing.assert_allclose(res.of("A"), 1e-3 * np.exp(-0.1 * t), rtol=1e-6)


def test_result_shape_and_names():
    crn = CRN([reaction("A -> B", k=1.0)])
    res = simulate(crn, {"A": 1.0}, t_end_s=1.0)
    assert res.species_names == ["A", "B"]
    assert res.conc.shape == (2, len(res.t))
    assert set(res.final()) == {"A", "B"}


def test_invalid_inputs():
    crn = CRN([reaction("A -> B", k=1.0)])
    with pytest.raises(ValueError):
        simulate(crn, {"A": 1.0}, t_end_s=0.0)
    with pytest.raises(ValueError):
        simulate(crn, {"A": -1.0}, t_end_s=1.0)
    with pytest.raises(ValueError):
        simulate(crn, {"Z": 1.0}, t_end_s=1.0)  # CRN にない化学種
