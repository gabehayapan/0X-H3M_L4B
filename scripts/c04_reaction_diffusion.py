"""C-04（参考）: 1次元の反応拡散モデルで、波の伝わり方とぶつかり方をシミュレートする。

1. 左端から出た1つのパルスが右へ進む → 速さ [mm/s] を測り、解析解と比べる
2. 両端から出た2つのパルスが真ん中でぶつかる → 消える（興奮性の媒質の特徴）

パラメータは BZ 反応の実測値ではなく、拡散係数だけを小さな分子の典型値に合わせた例示値。
実行:  uv run python scripts/c04_reaction_diffusion.py
出力:  outputs/figures/c04_reaction_diffusion.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from chemcomp.reaction_diffusion import (
    FHNParams,
    Grid,
    front_positions,
    measure_speed,
    nagumo_front_speed,
    simulate,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"

GRID = Grid(length_mm=6.0, dx_mm=0.01)  # 長さ 6 mm、格子間隔 10 µm（波面の幅 ~60 µm より十分細かい）
DT_S = 0.01  # 時間刻み [s]（安定条件 dx²/(2D) = 0.025 s より小さい）
T_END_S = 260.0  # 計算する時間 [s]
SEED_MM = 0.3  # 最初に興奮させる端の幅 [mm]
SPEED_FIT_MM = (1.0, 4.5)  # 速さを測る区間 [mm]（出発直後と右端の近くを避ける）
S_PER_MIN = 60.0  # [s/min]


def kymograph(ax, times, frames, title):
    """横軸 = 位置、縦軸 = 時間、色 = u の図（波の軌跡が線として見える）。"""
    x = GRID.x
    im = ax.imshow(frames, aspect="auto", origin="lower", cmap="magma", vmin=0.0, vmax=1.0,
                   extent=[x[0], x[-1], times[0], times[-1]])
    ax.set_xlabel("position x [mm]")
    ax.set_ylabel("time t [s]")
    ax.set_title(title, fontsize=10)
    return im


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    params = FHNParams()
    x = GRID.x
    analytic = nagumo_front_speed(params.diffusion_mm2_s, params.rate_per_s, params.threshold)

    # 1. 1つのパルス
    t1, f1 = simulate(np.where(x < SEED_MM, 1.0, 0.0), GRID, DT_S, T_END_S, params)
    pulse_speed = measure_speed(t1, front_positions(x, f1), *SPEED_FIT_MM)

    # 参考: 回復のない双安定モデルの波面（解析解の検算用）
    t0, f0 = simulate(np.where(x < SEED_MM, 1.0, 0.0), GRID, DT_S, T_END_S, params, excitable=False)
    front_speed = measure_speed(t0, front_positions(x, f0), *SPEED_FIT_MM)

    # 2. 両端から2つのパルス
    t2, f2 = simulate(np.where((x < SEED_MM) | (x > GRID.length_mm - SEED_MM), 1.0, 0.0),
                      GRID, DT_S, T_END_S, params)
    max_u = f2.max(axis=1)
    alive = t2[max_u > 0.5]

    print(f"拡散係数 D = {params.diffusion_mm2_s} mm²/s, 反応の速さ k = {params.rate_per_s} 1/s, "
          f"しきい値 a = {params.threshold}, 回復の遅さ ε = {params.epsilon}\n")
    print(f"{'':<28} | {'速さ [mm/s]':>11} | {'[mm/min]':>8}")
    print("-" * 54)
    print(f"{'解析解 sqrt(Dk/2)(1-2a)':<28} | {analytic:>11.4f} | {analytic * S_PER_MIN:>8.2f}")
    print(f"{'双安定モデルの波面（数値）':<28} | {front_speed:>11.4f} | {front_speed * S_PER_MIN:>8.2f}")
    print(f"{'興奮性モデルのパルス（数値）':<28} | {pulse_speed:>11.4f} | {pulse_speed * S_PER_MIN:>8.2f}")
    print(f"\n波面の数値解と解析解の差: {abs(front_speed - analytic) / analytic:.2%}")
    print(f"パルスは解析解より {1 - pulse_speed / analytic:.0%} 遅い（回復変数が後ろから引き戻すため）")
    print(f"\nぶつかる2つのパルス: 興奮（u > 0.5）が残っていたのは t ≤ {alive.max():.0f} s まで。"
          f"最終時刻の最大値 u = {max_u[-1]:.3f} → 消滅")
    print(f"6 mm 進むのにかかる時間: 約 {GRID.length_mm / pulse_speed / S_PER_MIN:.1f} 分"
          f"（電子回路の信号と比べて桁違いに遅い = PROJECT.md の課題 P2）")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    kymograph(axes[0], t1, f1, f"one pulse: speed = {pulse_speed * S_PER_MIN:.2f} mm/min\n"
                               f"(bistable front analytic: {analytic * S_PER_MIN:.2f} mm/min)")
    im = kymograph(axes[1], t2, f2, "two pulses collide and annihilate")
    axes[1].set_ylabel("")
    fig.colorbar(im, ax=axes, label="excitation u [-]")
    fig.savefig(OUT_DIR / "c04_reaction_diffusion.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n図を保存: {OUT_DIR / 'c04_reaction_diffusion.png'}")


if __name__ == "__main__":
    main()
