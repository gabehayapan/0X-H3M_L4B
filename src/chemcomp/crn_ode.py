"""CRN から ODE の右辺を自動で作る（M2-04、質量作用則）。

背景は RESEARCH_NOTES.md「M2-02」§9。反応の一覧から次の2つを作り、掛け算で右辺にする。

    S : 量論行列（化学種 × 反応）。S[i, j] = 反応 j で化学種 i が何個増えるか（減るなら負）
    R : 反応物行列（化学種 × 反応）。R[i, j] = 反応 j の反応物として化学種 i が何個いるか

    反応速度   v_j = k_j × Π_i [c_i]^R[i, j]      [M/s]（質量作用則）
    右辺       dc/dt = S · v                       [M/s]

例: A + B ⇄ C（反応1: A + B → C、反応2: C → A + B）

         反応1  反応2              反応1  反応2
    S = A [ -1    +1 ]       R = A [ 1     0 ]
        B [ -1    +1 ]           B [ 1     0 ]
        C [ +1    -1 ]           C [ 0     1 ]

    v = (k1·[A]·[B],  k2·[C])
"""

from collections.abc import Callable

import numpy as np

from chemcomp.crn import CRN


def stoichiometry_matrix(crn: CRN) -> np.ndarray:
    """量論行列 S（形: 化学種の数 × 反応の数）。行の並びは crn.species_names。"""
    index = {name: i for i, name in enumerate(crn.species_names)}
    s = np.zeros((len(index), len(crn.reactions)))
    for j, r in enumerate(crn.reactions):
        for name, n in r.reactants.items():
            s[index[name], j] -= n
        for name, n in r.products.items():
            s[index[name], j] += n
    return s


def reactant_matrix(crn: CRN) -> np.ndarray:
    """反応物行列 R（形: 化学種の数 × 反応の数）。速度式の指数になる。"""
    index = {name: i for i, name in enumerate(crn.species_names)}
    r_mat = np.zeros((len(index), len(crn.reactions)))
    for j, r in enumerate(crn.reactions):
        for name, n in r.reactants.items():
            r_mat[index[name], j] = n
    return r_mat


def rate_constants(crn: CRN) -> np.ndarray:
    """速度定数のベクトル k（反応の順）。単位は反応ごとに違う（Reaction.rate_unit）。"""
    return np.array([r.k for r in crn.reactions], dtype=float)


def _rates(k: np.ndarray, r_mat: np.ndarray, conc: np.ndarray) -> np.ndarray:
    # conc[:, None] ** r_mat は「化学種 × 反応」の表。指数 0 の項は 1 になるので積に影響しない
    return k * np.prod(conc[:, None] ** r_mat, axis=0)


def reaction_rates(crn: CRN, conc: np.ndarray) -> np.ndarray:
    """各反応の速度 v [M/s]（質量作用則）。conc は crn.species_names の順の濃度 [M]。"""
    return _rates(rate_constants(crn), reactant_matrix(crn), np.asarray(conc, dtype=float))


def make_rhs(crn: CRN) -> Callable[[float, np.ndarray], np.ndarray]:
    """solve_ivp に渡せる右辺 f(t, c) = S · v(c) を返す。

    S, R, k は最初に1回だけ作っておき、毎ステップ作り直さない。
    """
    s = stoichiometry_matrix(crn)
    r_mat = reactant_matrix(crn)
    k = rate_constants(crn)

    def rhs(_t: float, conc: np.ndarray) -> np.ndarray:
        return s @ _rates(k, r_mat, np.asarray(conc, dtype=float))

    return rhs


def concentrations_vector(crn: CRN, values: dict[str, float]) -> np.ndarray:
    """化学種名 → 濃度 [M] の辞書を、crn.species_names の順のベクトルにする。書かれていない化学種は 0。"""
    unknown = set(values) - set(crn.species_names)
    if unknown:
        raise ValueError(f"CRN にない化学種: {sorted(unknown)}")
    return np.array([values.get(name, 0.0) for name in crn.species_names], dtype=float)
