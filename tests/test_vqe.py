"""M6-07 VQE の検算テスト（紙で分かる性質と、厳密解との一致）。"""

import numpy as np
import pytest

from chemcomp.constants import BOHR_ANGSTROM
from chemcomp.vqe import (
    H2_BOND_LENGTH_ANGSTROM,
    H2_COEFFS_HARTREE,
    H2_FCI_REFERENCE_HARTREE,
    ansatz_state,
    basis_state,
    cnot,
    energy,
    energy_with_shots,
    exact_ground_energy,
    hamiltonian,
    nuclear_repulsion_hartree,
    pauli_matrix,
    run_vqe,
)

H = hamiltonian(H2_COEFFS_HARTREE)


def test_pauli_ordering_left_is_q0():
    # Z(q0) は q0 = 1 の状態 |10⟩ に −1 を掛ける
    zi = pauli_matrix("ZI")
    assert np.vdot(basis_state("10"), zi @ basis_state("10")).real == pytest.approx(-1.0)
    assert np.vdot(basis_state("01"), zi @ basis_state("01")).real == pytest.approx(1.0)


def test_cnot_truth_table():
    # 制御 q0、標的 q1: |10⟩ → |11⟩、|00⟩ はそのまま
    assert np.allclose(cnot(0, 1) @ basis_state("10"), basis_state("11"))
    assert np.allclose(cnot(0, 1) @ basis_state("00"), basis_state("00"))
    # 制御 q1、標的 q0: |01⟩ → |11⟩
    assert np.allclose(cnot(1, 0) @ basis_state("01"), basis_state("11"))


def test_hamiltonian_is_hermitian():
    assert np.allclose(H, H.conj().T)


def test_ansatz_is_normalized_and_starts_at_hf():
    assert np.linalg.norm(ansatz_state(0.7)) == pytest.approx(1.0)
    assert np.allclose(ansatz_state(0.0), basis_state("10"))  # θ = 0 はハートリー・フォック状態


def test_variational_principle():
    # どの θ でも E(θ) ≥ 厳密な基底エネルギー
    e0 = exact_ground_energy(H)
    assert all(energy(t, H) >= e0 - 1e-12 for t in np.linspace(-np.pi, np.pi, 101))


def test_vqe_matches_exact():
    _, e_vqe = run_vqe(H)
    assert e_vqe == pytest.approx(exact_ground_energy(H), abs=1e-9)


def test_total_energy_matches_fci_reference():
    # 電子のエネルギー ＋ 核の反発 が、同じ基底の厳密解（Full CI）の目安と合う
    e_total = exact_ground_energy(H) + nuclear_repulsion_hartree(H2_BOND_LENGTH_ANGSTROM)
    assert e_total == pytest.approx(H2_FCI_REFERENCE_HARTREE, abs=1e-3)


def test_nuclear_repulsion_one_bohr():
    # 距離 1 bohr なら反発はちょうど 1 Hartree
    assert nuclear_repulsion_hartree(BOHR_ANGSTROM) == pytest.approx(1.0)


def test_shot_noise_shrinks_with_more_shots():
    theta, _ = run_vqe(H)
    exact = energy(theta, H)
    rng = np.random.default_rng(seed=0)
    err_small = np.std([energy_with_shots(theta, H2_COEFFS_HARTREE, 100, rng) - exact for _ in range(200)])
    err_large = np.std([energy_with_shots(theta, H2_COEFFS_HARTREE, 10_000, rng) - exact for _ in range(200)])
    assert err_large < err_small / 5  # 100 倍の測定で誤差はおよそ 1/10
