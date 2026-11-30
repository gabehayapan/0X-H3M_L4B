"""M1-09: 1ビット化学メモリのデモ。ランダムな 0/1 列を「書き込み → 保持 → 読み取り」し、正しく読めた割合を見る。

保持時間と温度を変えて、どこまで正しく覚えていられるかを比べる。
読み取りは毎回 365 nm の弱い光（0.1 mW/cm² × 0.1 s）で行い、その副作用（M1-08）も含める。

⚠️ ε・Φ は説明用の例示値（M1-05 / M1-08 と同じ架空の分子）。

実行:  uv run python scripts/m1_09_memory_demo.py
出力:  outputs/figures/m1_09_memory_demo.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from chemcomp.components.bit_sequence import random_bits, run_sequence
from chemcomp.components.memory_bit import LightPulse, MemoryBit, ReadoutConfig, SwitchParams
from chemcomp.constants import ROOM_TEMPERATURE_K

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"

# --- 分子（M1-05 / M1-08 と同じ架空の分子） ---
PARAMS = SwitchParams(
    barrier_ev=1.2,  # 対称時の障壁高さ E_b [eV]
    asymmetry_ev=0.5,  # 形Bの不安定さ [eV]
    phi_ab=0.20,  # 量子収率 A→B [−]
    phi_ba=0.30,  # 量子収率 B→A [−]
    epsilon_a={365.0: 2.5e4, 450.0: 5.0e2},  # 形Aのモル吸光係数 [M⁻¹cm⁻¹]
    epsilon_b={365.0: 2.0e3, 450.0: 1.5e3},  # 形Bのモル吸光係数 [M⁻¹cm⁻¹]
)

# --- 操作（M1-05 / M1-08 と同じ光） ---
WRITE = LightPulse(365.0, 10.0, 10.0, "write")  # 紫外 10 mW/cm² × 10 s → 「1」
ERASE = LightPulse(450.0, 30.0, 30.0, "erase")  # 可視 30 mW/cm² × 30 s → 「0」
READ = LightPulse(365.0, 0.1, 0.1, "read")  # 読み取り光 0.1 mW/cm² × 0.1 s（副作用あり）
READOUT = ReadoutConfig(wavelength_nm=365.0, threshold=0.5)  # p_B ≥ 0.5 を「1」と読む

N_BITS = 40  # ランダム列の長さ [ビット]
SEED = 20261130  # 乱数シード（再現性のため固定）
HOLD_TIMES_S = [1.0, 10.0, 60.0, 300.0, 600.0, 1200.0, 1800.0, 3600.0]  # 保持時間 [s]
TEMPS_K = [ROOM_TEMPERATURE_K, 308.15]  # 25 °C, 35 °C [K]
EXAMPLE_HOLD_S = 60.0  # 時間変化を描く例の保持時間 [s]
EXAMPLE_BITS = 12  # 時間変化を描くビット数


def run(bits: list[int], hold_s: float, temperature_k: float):
    bit = MemoryBit(PARAMS, temperature_k, READOUT)
    return run_sequence(bit, bits, WRITE, ERASE, hold_s, read_pulse=READ)


def fmt(x: float | None) -> str:
    return "  -  " if x is None else f"{x * 100:5.1f}%"


def plot_example(ax, bits: list[int]) -> None:
    """保持 60 s での p_B の時間変化（最初の数ビット）。"""
    bit = MemoryBit(PARAMS, ROOM_TEMPERATURE_K, READOUT)
    t_all, p_all, t0 = [], [], 0.0
    for b in bits:
        for pulse in [WRITE if b == 1 else ERASE, LightPulse(0.0, 0.0, EXAMPLE_HOLD_S, "hold"), READ]:
            trace = bit.apply([pulse])
            t_all.append(t0 + trace.t)
            p_all.append(trace.p_b)
            t0 += pulse.duration_s
        read = bit.read()
        ax.text(t0, 1.03, f"{b}→{read.bit}", ha="center", fontsize=7,
                color="black" if read.bit == b else "red")
    ax.plot(np.concatenate(t_all), np.concatenate(p_all), color="black", lw=1)
    ax.axhline(READOUT.threshold, color="gray", ls="--", lw=0.8)
    ax.set_ylim(-0.02, 1.12)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("p_B [-]")
    ax.set_title(f"Example: write → hold {EXAMPLE_HOLD_S:.0f} s → read, 25 °C  (labels: written→read)", fontsize=9)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bits = random_bits(N_BITS, SEED)
    print(f"書き込むビット列（{N_BITS} ビット, seed={SEED}, 「1」は {sum(bits)} 個）:")
    print("  " + "".join(map(str, bits)) + "\n")

    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(9, 7))
    for temp in TEMPS_K:
        label = f"{temp - 273.15:.0f} °C"
        print(f"=== {label} ===")
        print(f"  {'保持 [s]':>8} | {'全体':>6} | {'「1」':>6} | {'「0」':>6} | 読み出したビット列")
        acc = []
        for hold in HOLD_TIMES_S:
            r = run(bits, hold, temp)
            acc.append(r.accuracy)
            read_str = "".join(str(b) if b == w else "x" for b, w in zip(r.read_bits, bits))
            print(f"  {hold:>8.0f} | {fmt(r.accuracy)} | {fmt(r.accuracy_for(1))} | {fmt(r.accuracy_for(0))} | {read_str}")
        print()
        ax_top.semilogx(HOLD_TIMES_S, np.array(acc) * 100, "o-", label=label)

    zeros_share = 100 * (N_BITS - sum(bits)) / N_BITS
    ax_top.axhline(zeros_share, color="gray", ls=":", lw=0.8)
    ax_top.text(HOLD_TIMES_S[0], zeros_share + 2, "all 1s lost (only 0s correct)", fontsize=7, color="gray")
    ax_top.set_xlabel("hold time [s]")
    ax_top.set_ylabel("bits read correctly [%]")
    ax_top.set_ylim(0, 105)
    ax_top.set_title(f"1-bit chemical memory: {N_BITS} random bits, read at 365 nm (with read disturb)")
    ax_top.legend(fontsize=8)

    plot_example(ax_bottom, bits[:EXAMPLE_BITS])
    fig.tight_layout()
    fig.savefig(OUT_DIR / "m1_09_memory_demo.png", dpi=150)
    plt.close(fig)
    print("見方: 読み出したビット列の x は読み間違い。保持時間が「1」の寿命を超えると「1」だけが 0 に化ける。")
    print(f"図を保存: {OUT_DIR / 'm1_09_memory_demo.png'}")


if __name__ == "__main__":
    main()
