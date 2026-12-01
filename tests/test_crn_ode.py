"""CRN → ODE 右辺の検算テスト（M2-04）。答えが紙で分かるケースだけを使う。"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from chemcomp.crn import CRN, reaction
from chemcomp.crn_ode import (
    concentrations_vector,
    make_rhs,
    reactant_matrix,
    reaction_rates,
    stoichiometry_matrix,
)


def _solve(crn: CRN, c0: dict[str, float], t_end: float, t_eval: np.ndarray) -> np.ndarray:
    sol = solve_ivp(make_rhs(crn), (0.0, t_end), concentrations_vector(crn, c0), t_eval=t_eval,
                    method="LSODA", rtol=1e-9, atol=1e-12)
    assert sol.success
    return sol.y


def test_matrices_for_reversible_binding():
    # RESEARCH_NOTES.md M2-02 §9 の表と同じ S、R になる
    crn = CRN([reaction("A + B -> C", k=2.0), reaction("C -> A + B", k=0.5)])
    assert crn.species_names == ["A", "B", "C"]
    np.testing.assert_array_equal(stoichiometry_matrix(crn), [[-1, 1], [-1, 1], [1, -1]])
    np.testing.assert_array_equal(reactant_matrix(crn), [[1, 0], [1, 0], [0, 1]])


def test_rhs_by_hand():
    # [A]=0.3, [B]=0.2, [C]=0.1 M のとき v = (2.0·0.3·0.2, 0.5·0.1) = (0.12, 0.05)
    # d[A]/dt = d[B]/dt = -0.12 + 0.05 = -0.07、d[C]/dt = +0.07
    crn = CRN([reaction("A + B -> C", k=2.0), reaction("C -> A + B", k=0.5)])
    c = concentrations_vector(crn, {"A": 0.3, "B": 0.2, "C": 0.1})
    np.testing.assert_allclose(reaction_rates(crn, c), [0.12, 0.05])
    np.testing.assert_allclose(make_rhs(crn)(0.0, c), [-0.07, -0.07, 0.07])


def test_dimerization_counts_two_molecules():
    # 2X → Y: v = k[X]²。X は1回の反応で2個減る → d[X]/dt = -2k[X]²、d[Y]/dt = +k[X]²
    crn = CRN([reaction("2X -> Y", k=3.0)])
    np.testing.assert_allclose(make_rhs(crn)(0.0, np.array([0.5, 0.0])), [-1.5, 0.75])


def test_zero_order_source_and_decay():
    # ∅ → Y (k0 [M/s])、Y → ∅ (k1 [/s])。Y=0 のとき増える速さは k0、定常状態は k0/k1 = 0.01 M
    crn = CRN([reaction("-> Y", k=1e-3), reaction("Y -> ", k=0.1)])
    np.testing.assert_allclose(make_rhs(crn)(0.0, np.array([0.0])), [1e-3])
    np.testing.assert_allclose(make_rhs(crn)(0.0, np.array([1e-2])), [0.0], atol=1e-15)


def test_first_order_matches_analytic():
    # A → B: [A](t) = A0·exp(-k t)、[B](t) = A0·(1 - exp(-k t))   （ISSUES.md M2-04 の完了条件）
    k, a0 = 0.3, 1.0  # [/s], [M]
    t = np.linspace(0.0, 10.0, 21)  # [s]
    y = _solve(CRN([reaction("A -> B", k=k)]), {"A": a0}, 10.0, t)
    np.testing.assert_allclose(y[0], a0 * np.exp(-k * t), atol=1e-7)
    np.testing.assert_allclose(y[1], a0 * (1 - np.exp(-k * t)), atol=1e-7)


def test_reversible_reaches_equilibrium_constant():
    # A ⇌ B: 平衡で [B]/[A] = K = kf/kb   （ISSUES.md M2-04 の完了条件）
    kf, kb = 2.0, 0.5  # [/s]
    crn = CRN([reaction("A -> B", k=kf), reaction("B -> A", k=kb)])
    y = _solve(crn, {"A": 1.0}, 20.0, np.array([20.0]))
    assert y[1, -1] / y[0, -1] == pytest.approx(kf / kb, rel=1e-6)
    assert y[0, -1] + y[1, -1] == pytest.approx(1.0, rel=1e-9)  # 総量は変わらない


def test_unknown_species_in_initial_condition_is_rejected():
    crn = CRN([reaction("A -> B", k=1.0)])
    with pytest.raises(ValueError):
        concentrations_vector(crn, {"Z": 1.0})
