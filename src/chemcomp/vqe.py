"""H₂ 分子の VQE（変分量子固有値ソルバ）を NumPy だけで実装する（M6-07、学習目的）。

量子コンピュータは使わず、量子状態をベクトル（状態ベクトル）、ゲートを行列として計算する。

■ 問題: 分子の一番低いエネルギー（基底状態エネルギー）E₀ を求めたい
    H|ψ⟩ = E|ψ⟩ の最小の固有値が E₀
■ 厳密解: 行列 H を対角化すればよい（2量子ビットなら 4×4 行列なので一瞬）
■ VQE の考え方: パラメータ θ で形を変えられる量子状態 |ψ(θ)⟩ を用意し、
    E(θ) = ⟨ψ(θ)|H|ψ(θ)⟩ を θ について最小化する。
    変分原理により E(θ) ≥ E₀ がいつも成り立つので、最小値は上から E₀ に近づく。

■ 量子ビットの並び（このモジュールの約束）
    状態 |q0 q1⟩ の添字 = 2·q0 + q1（左が q0）。パウリ文字列 "XZ" は X(q0) ⊗ Z(q1)。
    ※ Qiskit は逆順（右が q0）なので、係数表を写すときは文字列を反転する。
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from chemcomp.constants import BOHR_ANGSTROM

# ---------- 1量子ビットの基本行列 ----------
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


def pauli_matrix(label: str) -> np.ndarray:
    """パウリ文字列（例 "XZ"）をテンソル積の行列にする。左の文字が q0。"""
    m = np.array([[1.0 + 0j]])
    for ch in label:
        m = np.kron(m, PAULI[ch])
    return m


# ---------- H₂ のハミルトニアン（2量子ビットに縮約したもの） ----------
H2_BOND_LENGTH_ANGSTROM = 0.735  # 結合長 [Å]（平衡距離付近）

# 係数 [Hartree]。STO-3G 基底、パリティ変換 ＋ 対称性で 2 量子ビットに縮約した形。
# 出典: Qiskit の教材で広く使われる H₂ (0.735 Å) の係数（Qiskit 表記の "IZ" が、このモジュールの "ZI"）。
# ⚠️ 一次文献（例: O'Malley et al., Phys. Rev. X 6, 031007 (2016)）との照合は未実施。
#    検算として、全エネルギーが同じ基底の厳密解（Full CI）の目安と合うことをテストで確認している。
# 核間の反発エネルギーは含まない（電子のエネルギーだけ）。
H2_COEFFS_HARTREE = {
    "II": -1.052373245772859,  # 定数項
    "ZI": 0.39793742484318045,  # Z(q0)
    "IZ": -0.39793742484318045,  # Z(q1)
    "ZZ": -0.01128010425623538,  # Z(q0)Z(q1)
    "XX": 0.18093119978423156,  # X(q0)X(q1)。|10⟩ と |01⟩ を混ぜる（電子相関の源）
}
# 同じ基底（STO-3G）・同じ結合長での厳密解（Full CI）の全エネルギーの目安 [Hartree]（要一次確認）
H2_FCI_REFERENCE_HARTREE = -1.1373


def hamiltonian(coeffs: dict[str, float]) -> np.ndarray:
    """係数表から行列 H = Σ c_P · P を作る。"""
    n = len(next(iter(coeffs)))
    h = np.zeros((2**n, 2**n), dtype=complex)
    for label, c in coeffs.items():
        h += c * pauli_matrix(label)
    return h


def nuclear_repulsion_hartree(bond_length_angstrom: float) -> float:
    """2つの陽子の反発エネルギー 1/R [Hartree]（R は bohr 単位）。"""
    return 1.0 / (bond_length_angstrom / BOHR_ANGSTROM)


def exact_ground_energy(h: np.ndarray) -> float:
    """厳密解: H を対角化して最小の固有値を返す [Hartree]。"""
    return float(np.linalg.eigvalsh(h)[0])


# ---------- 量子回路（状態ベクトルにゲート行列を順に掛けていく） ----------

def ry(theta: float) -> np.ndarray:
    """Y軸まわりの回転ゲート Ry(θ) = exp(−iθY/2)。実数の重ね合わせを作る。"""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def on_qubit(gate: np.ndarray, qubit: int, n_qubits: int = 2) -> np.ndarray:
    """1量子ビットのゲートを、指定した量子ビットだけに作用する行列に広げる。"""
    m = np.array([[1.0 + 0j]])
    for q in range(n_qubits):
        m = np.kron(m, gate if q == qubit else I2)
    return m


def cnot(control: int, target: int) -> np.ndarray:
    """CNOT（制御量子ビットが 1 のときだけ標的を反転）の 4×4 行列（2量子ビット）。"""
    m = np.zeros((4, 4), dtype=complex)
    for idx in range(4):
        bits = [(idx >> 1) & 1, idx & 1]  # [q0, q1]
        if bits[control] == 1:
            bits[target] ^= 1
        m[2 * bits[0] + bits[1], idx] = 1.0
    return m


def basis_state(bits: str) -> np.ndarray:
    """計算基底の状態 |bits⟩（例 "10"）の状態ベクトル。"""
    v = np.zeros(2 ** len(bits), dtype=complex)
    v[int(bits, 2)] = 1.0
    return v


def ansatz_state(theta: float) -> np.ndarray:
    """1パラメータの試行状態 |ψ(θ)⟩ = cos(θ/2)|10⟩ + sin(θ/2)|01⟩。

    回路: |00⟩ → X(q0) → |10⟩（ハートリー・フォック状態に対応）
          → Ry(θ) on q1 → cos|10⟩ + sin|11⟩
          → CNOT(制御 q1, 標的 q0) → cos|10⟩ + sin|01⟩
    H₂ の基底状態は |10⟩ と |01⟩ の重ね合わせなので、1パラメータで届く。
    """
    psi = basis_state("00")
    psi = on_qubit(X, 0) @ psi
    psi = on_qubit(ry(theta), 1) @ psi
    psi = cnot(control=1, target=0) @ psi
    return psi


def energy(theta: float, h: np.ndarray) -> float:
    """E(θ) = ⟨ψ(θ)|H|ψ(θ)⟩ [Hartree]（状態ベクトルから厳密に計算）。"""
    psi = ansatz_state(theta)
    return float(np.real(np.vdot(psi, h @ psi)))


def energy_with_shots(theta: float, coeffs: dict[str, float], shots: int,
                      rng: np.random.Generator) -> float:
    """実機のように「測定の回数（shots）」から E(θ) を見積もる [Hartree]。

    パウリ項 P を測ると結果は +1 か −1。+1 が出る確率は (1 + ⟨P⟩)/2。
    これを shots 回くり返した平均で ⟨P⟩ を見積もるので、統計誤差（~ 1/√shots）が乗る。
    """
    psi = ansatz_state(theta)
    total = 0.0
    for label, c in coeffs.items():
        if set(label) == {"I"}:
            total += c  # 定数項は測る必要がない
            continue
        expval = float(np.real(np.vdot(psi, pauli_matrix(label) @ psi)))
        p_plus = float(np.clip((1.0 + expval) / 2.0, 0.0, 1.0))
        n_plus = rng.binomial(shots, p_plus)
        total += c * (2.0 * n_plus / shots - 1.0)
    return total


def run_vqe(h: np.ndarray) -> tuple[float, float]:
    """θ ∈ [−π, π] で E(θ) を最小化する。戻り値: (最適な θ [rad], 最小エネルギー [Hartree])。"""
    res = minimize_scalar(lambda t: energy(t, h), bounds=(-np.pi, np.pi), method="bounded",
                          options={"xatol": 1e-10})
    return float(res.x), float(res.fun)
