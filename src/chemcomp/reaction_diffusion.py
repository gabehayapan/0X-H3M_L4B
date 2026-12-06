"""1次元の反応拡散モデル（副軸の参考: 系統B「反応拡散系」, C-04）。

BZ反応のような「興奮性の媒質」を、最も単純なモデルで表す。

■ 双安定モデル（Nagumo / Schlögl 方程式）: 波面が一定の速さで進む

    ∂u/∂t = D ∂²u/∂x² + k · u (1 − u)(u − a)

    - u : 反応の進み具合（0 = 静止、1 = 興奮）[−]
    - D : 拡散係数 [mm²/s]
    - k : 反応の速さ [1/s]
    - a : しきい値 [−]（0 < a < 1/2 のとき u = 1 の領域が広がる）

    波面の速さは解析的に求まる（検算に使う）:  c = sqrt(D·k / 2) · (1 − 2a)   [mm/s]

■ 興奮性モデル（FitzHugh–Nagumo 方程式）: パルス（波）が進み、ぶつかると消える

    ∂u/∂t = D ∂²u/∂x² + k · [u (1 − u)(u − a) − v]
    ∂v/∂t = k · ε · (u − γ v)

    - v : 回復変数 [−]（興奮のあとに上がって u を 0 に引き戻す。拡散しないとする）
    - ε : 回復の遅さ [−]（小さいほど回復が遅い。ε ≪ 1 のときパルスの速さ ≈ 上の c）
    - γ : 回復変数の減衰 [−]

    興奮したあとの場所はしばらく再び興奮できない（不応期）。
    そのため正面からぶつかった2つのパルスは、互いに通り抜けられずに消える。

数値解法: 中心差分（2次精度）＋ 陽的オイラー法。端は「流れ出さない」境界（ノイマン条件）。
陽的オイラーは dt < dx² / (2D) でないと発散するので、関数内で確認する。
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    """1次元の格子。"""

    length_mm: float  # 領域の長さ [mm]
    dx_mm: float  # 格子の間隔 [mm]

    @property
    def x(self) -> np.ndarray:
        """格子点の位置 [mm]。"""
        n = int(round(self.length_mm / self.dx_mm)) + 1
        return np.linspace(0.0, self.length_mm, n)


def laplacian_neumann(u: np.ndarray, dx: float) -> np.ndarray:
    """∂²u/∂x² の中心差分。端では外側に鏡写しの点があるとみなす（∂u/∂x = 0、何も流れ出ない）。"""
    lap = np.empty_like(u)
    lap[1:-1] = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / dx**2
    lap[0] = 2.0 * (u[1] - u[0]) / dx**2
    lap[-1] = 2.0 * (u[-2] - u[-1]) / dx**2
    return lap


def check_stability(diffusion_mm2_s: float, dx_mm: float, dt_s: float) -> None:
    """陽的オイラー法の安定条件 dt < dx² / (2D) を確認する。"""
    dt_max = dx_mm**2 / (2.0 * diffusion_mm2_s)
    if dt_s >= dt_max:
        raise ValueError(f"dt = {dt_s} s は不安定。dt < {dt_max:.3g} s にする必要がある")


def nagumo_front_speed(diffusion_mm2_s: float, rate_per_s: float, threshold: float) -> float:
    """双安定モデルの波面の速さ（解析解）[mm/s]。"""
    return float(np.sqrt(diffusion_mm2_s * rate_per_s / 2.0) * (1.0 - 2.0 * threshold))


@dataclass(frozen=True)
class FHNParams:
    """FitzHugh–Nagumo モデルのパラメータ。"""

    diffusion_mm2_s: float = 2.0e-3  # 拡散係数 [mm²/s]（小さな分子の水中の値 ~2×10⁻⁹ m²/s）
    rate_per_s: float = 1.0  # 反応の速さ k [1/s]
    threshold: float = 0.1  # しきい値 a [−]
    epsilon: float = 0.005  # 回復の遅さ ε [−]
    gamma: float = 1.0  # 回復変数の減衰 γ [−]


def simulate(u0: np.ndarray, grid: Grid, dt_s: float, t_end_s: float, params: FHNParams,
             excitable: bool = True, save_every: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """反応拡散方程式を解き、(保存した時刻 [s], u の時空間配列 [時刻, 位置]) を返す。

    excitable=False のときは回復変数を使わない双安定モデル（Nagumo）になる。
    """
    check_stability(params.diffusion_mm2_s, grid.dx_mm, dt_s)
    k, a, eps, gam, d = (params.rate_per_s, params.threshold, params.epsilon,
                         params.gamma, params.diffusion_mm2_s)
    u = np.asarray(u0, dtype=float).copy()
    v = np.zeros_like(u)
    n_steps = int(round(t_end_s / dt_s))
    times, frames = [0.0], [u.copy()]
    for step in range(1, n_steps + 1):
        reaction = k * u * (1.0 - u) * (u - a)
        if excitable:
            du = d * laplacian_neumann(u, grid.dx_mm) + reaction - k * v
            v = v + dt_s * k * eps * (u - gam * v)
        else:
            du = d * laplacian_neumann(u, grid.dx_mm) + reaction
        u = u + dt_s * du
        if step % save_every == 0:
            times.append(step * dt_s)
            frames.append(u.copy())
    return np.array(times), np.array(frames)


def front_positions(x: np.ndarray, frames: np.ndarray, level: float = 0.5) -> np.ndarray:
    """各時刻で u ≥ level の点のうち一番右の位置 [mm]（なければ NaN）。右へ進む波の先頭を表す。"""
    pos = np.full(len(frames), np.nan)
    for i, u in enumerate(frames):
        above = np.nonzero(u >= level)[0]
        if above.size:
            pos[i] = x[above[-1]]
    return pos


def measure_speed(times: np.ndarray, positions: np.ndarray, x_min: float, x_max: float) -> float:
    """波の先頭が x_min〜x_max にある間の位置を直線で近似し、その傾き（速さ）[mm/s] を返す。

    出発直後（形が整う前）と端の近く（境界の影響）を避けるために範囲を限る。
    """
    mask = np.isfinite(positions) & (positions >= x_min) & (positions <= x_max)
    if mask.sum() < 2:
        raise ValueError("指定範囲に波の先頭の点が2つ以上ない")
    slope, _ = np.polyfit(times[mask], positions[mask], 1)
    return float(slope)
