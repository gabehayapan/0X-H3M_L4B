"""化学リザバー計算（C-01、副軸 C）: ランダムな反応ネットワークを「計算機」として使う。

考え方（RESEARCH_NOTES.md「C-01」）:
    入力 u(t) で、撹拌槽（CSTR）に流し込む化学種 X0 の濃度を変える
        ↓
    ランダムな反応ネットワークの中で、各化学種の濃度が入力の「履歴」に応じて複雑に変わる（中身は設計しない）
        ↓
    各ステップの終わりに全化学種の濃度を測り、その線形結合（重み付きの足し算）だけを学習して答えを出す

撹拌槽（CSTR: continuous stirred tank reactor）の式:
    dc/dt = S·v(c)  +  D·(c_feed − c)                          [M/s]
            ↑反応（M2-04 の質量作用則）   ↑流れ込み − 流れ出し
    D      : 希釈率 = 流量 / 体積 [1/s]（1/D が液が入れ替わる平均時間）
    c_feed : 流れ込む液の濃度 [M]。入力 u ∈ [0, 1] で X0 だけを変える: c_feed[X0] = C_FEED × u
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from chemcomp.crn import CRN, Reaction
from chemcomp.crn_ode import make_rhs

INPUT_SPECIES = "X0"  # 入力で流し込む濃度を変える化学種


def species_name(i: int) -> str:
    return f"X{i}"


def random_crn(n_species: int, n_bimolecular: int, rng: np.random.Generator,
               k_uni_range: tuple[float, float] = (1e-2, 1.0),
               k_bi_range: tuple[float, float] = (1e1, 1e3)) -> CRN:
    """ランダムな反応ネットワークを作る。

    1. つながりの保証: X1〜X(n−1) のそれぞれに、番号の小さい化学種から1本の1次反応 Xi → Xj を張る
       （X0 から全化学種へたどり着ける = どの化学種も入力の影響を受ける）
    2. 非線形性: 2次反応 Xi + Xj → Xk をランダムに n_bimolecular 本加える
       （質量作用則で速度が濃度の積になる = 入力の「掛け算」が自然に生まれる）

    速度定数は対数で一様に選ぶ（桁がばらつく実際の反応に近づけるため）。
      k_uni_range : 1次反応 [/s]
      k_bi_range  : 2次反応 [/M/s]（1 mM なら k·c ≈ 0.01〜1 /s で、1次反応と同じくらいの速さ）
    """
    if n_species < 2:
        raise ValueError("化学種は2つ以上")

    def log_uniform(lo: float, hi: float) -> float:
        return float(10 ** rng.uniform(np.log10(lo), np.log10(hi)))

    reactions = []
    for j in range(1, n_species):
        i = int(rng.integers(0, j))
        reactions.append(Reaction({species_name(i): 1}, {species_name(j): 1},
                                  log_uniform(*k_uni_range), label="uni"))
    for _ in range(n_bimolecular):
        a, b = (int(x) for x in rng.integers(0, n_species, size=2))
        c = int(rng.integers(0, n_species))
        reactants = {species_name(a): 1} if a != b else {species_name(a): 2}
        if b != a:
            reactants[species_name(b)] = 1
        reactions.append(Reaction(reactants, {species_name(c): 1},
                                  log_uniform(*k_bi_range), label="bi"))
    return CRN(reactions)


@dataclass(frozen=True)
class CSTR:
    """撹拌槽の運転条件。"""

    dilution_per_s: float  # 希釈率 D = 流量 / 体積 [1/s]
    feed_conc_m: float  # u = 1 のときに流し込む X0 の濃度 [M]
    step_s: float  # 入力 u を一定に保つ時間（1ステップ）[s]


def run_reservoir(crn: CRN, cstr: CSTR, inputs: np.ndarray,
                  rtol: float = 1e-6, atol: float = 1e-12) -> np.ndarray:
    """入力の列 u_0, u_1, … を1ステップずつ与え、各ステップの終わりの濃度を返す。

    戻り値: 形 (ステップ数, 化学種の数) の濃度 [M]。槽は最初は空（全部 0）。
    """
    reaction_rhs = make_rhs(crn)
    names = crn.species_names
    feed_index = names.index(INPUT_SPECIES)
    d = cstr.dilution_per_s

    conc = np.zeros(len(names))
    states = np.empty((len(inputs), len(names)))
    for step, u in enumerate(inputs):
        feed = np.zeros(len(names))
        feed[feed_index] = cstr.feed_conc_m * float(u)

        def rhs(t: float, c: np.ndarray, feed: np.ndarray = feed) -> np.ndarray:
            return reaction_rhs(t, c) + d * (feed - c)

        sol = solve_ivp(rhs, (0.0, cstr.step_s), conc, method="LSODA", rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f"積分に失敗: {sol.message}")
        conc = np.maximum(sol.y[:, -1], 0.0)  # 数値誤差でわずかに負になるのを防ぐ
        states[step] = conc
    return states


# ---------- 読み出し（線形回帰）----------

@dataclass
class Readout:
    """線形の読み出し y ≈ w · 標準化した特徴 + b。"""

    mean: np.ndarray  # 特徴の平均（学習データから）
    std: np.ndarray  # 特徴の標準偏差（学習データから。0 のものは 1 に置き換え）
    weights: np.ndarray  # 重み（最後の要素がバイアス b）

    def predict(self, features: np.ndarray) -> np.ndarray:
        x = (features - self.mean) / self.std
        return x @ self.weights[:-1] + self.weights[-1]


def fit_readout(features: np.ndarray, target: np.ndarray, ridge: float = 1e-6) -> Readout:
    """リッジ回帰で重みを求める（閉じた式）。

        w = (Xᵀ X + λ I)⁻¹ Xᵀ y       X: 標準化した特徴 ＋ バイアス用の 1 の列

    λ（ridge）は重みが大きくなりすぎるのを防ぐ小さな罰則 [−]。特徴を標準化しているので単位はない。
    バイアスの列には罰則をかけない。
    """
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    x = np.column_stack([(features - mean) / std, np.ones(len(features))])
    penalty = ridge * np.eye(x.shape[1])
    penalty[-1, -1] = 0.0
    weights = np.linalg.solve(x.T @ x + penalty, x.T @ target)
    return Readout(mean=mean, std=std, weights=weights)


def nrmse(target: np.ndarray, prediction: np.ndarray) -> float:
    """正規化した二乗平均平方根誤差 [−]。0 = 完璧、1 = 「いつも平均値を答える」のと同じ。"""
    return float(np.sqrt(np.mean((target - prediction) ** 2)) / np.std(target))
