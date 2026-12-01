"""CRN シミュレータ（M2-05）: CRN と初期濃度から、化学種ごとの濃度の時系列を計算する。

流れ:  CRN（M2-03） → ODE の右辺 dc/dt = S·v（M2-04） → solve_ivp で解く（この関数）

保存量（conserved quantities）:
    量論行列 S に対して w^T·S = 0 となるベクトル w があると、
        d(w·c)/dt = w^T·S·v = 0
    なので、w·c（濃度の重み付き和）は時間がたっても変わらない。
    例: A + B ⇄ C なら [A] + [C]（A の部品の総量）と [B] + [C] が一定。
        2A ⇄ A2 なら [A] + 2[A2]（A 原子の総数）が一定。
    w の集まりは S^T の零空間なので、scipy.linalg.null_space で求められる。
    供給 (∅ → X) や分解 (X → ∅) がある「開いた系」では、保存量が減る（なくなることもある）。
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import null_space

from chemcomp.crn import CRN
from chemcomp.crn_ode import concentrations_vector, make_rhs, stoichiometry_matrix

DEFAULT_POINTS = 201  # 結果を記録する時刻の数（t = 0 と t_end を含む）[−]
DEFAULT_RTOL = 1e-8  # 相対誤差の許容値 [−]
DEFAULT_ATOL = 1e-12  # 絶対誤差の許容値 [M]（扱う濃度 µM〜nM より十分小さく）


@dataclass
class SimulationResult:
    """シミュレーション結果。"""

    t: np.ndarray  # 時刻 [s]（形: 時刻の数）
    conc: np.ndarray  # 濃度 [M]（形: 化学種の数 × 時刻の数。行の並びは species_names）
    species_names: list[str]  # 化学種の名前

    def of(self, name: str) -> np.ndarray:
        """1つの化学種の濃度の時系列 [M]。"""
        return self.conc[self.species_names.index(name)]

    def final(self) -> dict[str, float]:
        """最後の時刻での濃度 [M]（化学種名 → 濃度）。"""
        return {name: float(c) for name, c in zip(self.species_names, self.conc[:, -1])}


def simulate(crn: CRN, initial: dict[str, float], t_end_s: float,
             t_eval: np.ndarray | None = None, method: str = "LSODA",
             rtol: float = DEFAULT_RTOL, atol: float = DEFAULT_ATOL) -> SimulationResult:
    """CRN を時刻 0 から t_end_s [s] まで解く。

    initial : 化学種名 → 初期濃度 [M]（書かれていない化学種は 0）
    t_eval  : 結果を記録する時刻 [s]。省略すると 0〜t_end_s を DEFAULT_POINTS 点で等間隔
    method  : solve_ivp のソルバ。LSODA は速い反応と遅い反応が混ざる（硬い）系にも自動で対応する
    """
    if t_end_s <= 0:
        raise ValueError(f"t_end_s は正の値: {t_end_s}")
    if any(v < 0 for v in initial.values()):
        raise ValueError(f"初期濃度は 0 以上: {initial}")
    if t_eval is None:
        t_eval = np.linspace(0.0, t_end_s, DEFAULT_POINTS)

    sol = solve_ivp(make_rhs(crn), (0.0, t_end_s), concentrations_vector(crn, initial),
                    t_eval=t_eval, method=method, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"積分に失敗: {sol.message}")
    return SimulationResult(t=sol.t, conc=sol.y, species_names=crn.species_names)


def conserved_quantities(crn: CRN) -> np.ndarray:
    """保存量の重みベクトル w を行に並べた行列（形: 保存量の数 × 化学種の数）。

    各行 w について w·c(t) が時間によらず一定になる。保存量がなければ 0 行。
    w は正規直交な基底なので、[A] + [C] のような「きれいな」形とは限らない（その線形結合になる）。
    """
    return null_space(stoichiometry_matrix(crn).T).T
