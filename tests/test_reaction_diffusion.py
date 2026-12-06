"""1次元反応拡散モデルの検算テスト（C-04）。"""

import numpy as np
import pytest

from chemcomp.reaction_diffusion import (
    FHNParams,
    Grid,
    check_stability,
    front_positions,
    laplacian_neumann,
    measure_speed,
    nagumo_front_speed,
    simulate,
)


def test_laplacian_of_parabola_is_constant():
    # u = x² の2階微分は 2（内部の点では中心差分が厳密に一致する）
    x = np.linspace(0.0, 1.0, 11)
    lap = laplacian_neumann(x**2, x[1] - x[0])
    assert lap[1:-1] == pytest.approx(2.0)


def test_pure_diffusion_conserves_total_amount():
    # 反応なし（k = 0）なら、流れ出ない境界のもとで物質の総量は変わらない
    grid = Grid(1.0, 0.01)
    x = grid.x
    u0 = np.exp(-((x - 0.3) / 0.05) ** 2)
    params = FHNParams(rate_per_s=0.0)
    _, frames = simulate(u0, grid, 0.01, 20.0, params, excitable=False)
    weights = np.full(len(x), grid.dx_mm)  # 台形則の重み（端は半分）
    weights[[0, -1]] /= 2.0
    assert np.sum(frames[-1] * weights) == pytest.approx(np.sum(u0 * weights), rel=1e-10)


def test_unstable_time_step_is_rejected():
    # dt ≥ dx²/(2D) は陽的オイラー法が発散するので受け付けない
    with pytest.raises(ValueError):
        check_stability(diffusion_mm2_s=2e-3, dx_mm=0.01, dt_s=0.05)


def test_bistable_front_speed_matches_analytic():
    # Nagumo 方程式の波面の速さ c = sqrt(D·k/2)·(1 − 2a) と、数値解の速さが一致する
    grid = Grid(6.0, 0.01)
    x = grid.x
    params = FHNParams()
    times, frames = simulate(np.where(x < 0.3, 1.0, 0.0), grid, 0.01, 150.0, params, excitable=False)
    speed = measure_speed(times, front_positions(x, frames), 1.0, 3.5)
    expected = nagumo_front_speed(params.diffusion_mm2_s, params.rate_per_s, params.threshold)
    assert speed == pytest.approx(expected, rel=0.02)


def test_excitable_pulse_travels_near_front_speed():
    # 回復が遅い（ε ≪ 1）とき、パルスの速さは双安定モデルの波面の速さに近い（少し遅い）
    grid = Grid(6.0, 0.01)
    x = grid.x
    params = FHNParams()
    times, frames = simulate(np.where(x < 0.3, 1.0, 0.0), grid, 0.01, 200.0, params)
    speed = measure_speed(times, front_positions(x, frames), 1.0, 4.5)
    expected = nagumo_front_speed(params.diffusion_mm2_s, params.rate_per_s, params.threshold)
    assert 0.8 * expected < speed < expected


def test_colliding_pulses_annihilate():
    # 両端から出た2つのパルスは、真ん中でぶつかると消える（不応期があるため通り抜けられない）
    grid = Grid(6.0, 0.01)
    x = grid.x
    u0 = np.where((x < 0.3) | (x > 5.7), 1.0, 0.0)
    times, frames = simulate(u0, grid, 0.01, 250.0, FHNParams())
    assert frames[np.argmin(np.abs(times - 100.0))].max() > 0.8  # ぶつかる前は興奮している
    assert frames[-1].max() < 0.05  # ぶつかった後はどこにも興奮が残らない
