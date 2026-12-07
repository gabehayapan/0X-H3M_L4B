"""M2-09: 光の NOT ゲートの伝達曲線（定常状態の「入力光 → 出力光」）。

制御光（入力、365 nm、形Aだけが吸収）を少しずつ強くし、そのときのプローブ光（520 nm、形Bだけが吸収）の
透過光（出力）を描く。D（全部が形Bのときのプローブ波長での吸光度）= 0.5, 1, 2, 3 で比べる。

- D は濃度で変える（ε は固定）。こうすると光反応の速さの比 a が D によらず一定になる
- 横軸は r = a·(I_制御 / I_プローブ)。M2-01 の見積もり表（a = 1）と同じ物差しで比べられる
- 実線 = シミュレーション（熱あり、optical_gate.transfer_curve）、点線 = M2-01 の式 10^(−D·r/(1+r))

⚠️ 分子の ε・Φ は説明用の架空の値（M2-08 のテストと同じ）。

実行:  uv run python scripts/m2_09_not_transfer.py
出力:  outputs/figures/m2_09_not_transfer.png
確認:  表の ON/OFF 比が 2.8 / 8.1 / 66 / 534、最大ゲイン（r 単位）が 1.15 / 2.30 / 4.61 / 6.91 になっている
       （M2-01 の見積もり表と一致）。熱ありとなしの差は 1% 未満
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from chemcomp.components.memory_bit import SwitchParams
from chemcomp.components.optical_gate import OpticalGate, not_estimate, photo_rate_ratio, transfer_curve
from chemcomp.constants import ROOM_TEMPERATURE_K

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"

CONTROL_NM = 365.0  # 制御光（入力）の波長 [nm]。形Aだけが吸収する
PROBE_NM = 520.0  # プローブ光（出力として測る）の波長 [nm]。形Bだけが吸収する
PROBE_MW_CM2 = 1.0  # プローブ光の強さ [mW/cm²]
PATH_CM = 1.0  # 層の厚さ [cm]
EPS_B_PROBE = 2.0e4  # プローブ波長での形Bのモル吸光係数 [M⁻¹cm⁻¹]

SWITCH = SwitchParams(
    barrier_ev=1.2,  # 対称時の障壁 [eV]（I-02 と同じ例示値）
    asymmetry_ev=0.5,  # 形Bの不安定さ [eV]
    phi_ab=0.2,  # 量子収率 A→B [−]
    phi_ba=0.3,  # 量子収率 B→A [−]
    epsilon_a={CONTROL_NM: 2.5e4, PROBE_NM: 0.0},  # 形Aの ε [M⁻¹cm⁻¹]
    epsilon_b={CONTROL_NM: 0.0, PROBE_NM: EPS_B_PROBE},  # 形Bの ε [M⁻¹cm⁻¹]
)

D_VALUES = [0.5, 1.0, 2.0, 3.0]  # 形Bの吸光度 D = ε_B·c·l [−]
R_OFF = 10.0  # 「入力 1」の強さ: r = 10（a = 1 ならプローブの 10 倍）[−]
R_MAX = 12.0  # 図の横軸の上限 [−]
R_STEP = 1.0e-5  # 傾きを求める差分の幅（r 単位）[−]


def gate_for(d: float) -> OpticalGate:
    """吸光度が D になる濃度の層を作る（c = D / (ε_B·l)）。"""
    return OpticalGate(SWITCH, d / (EPS_B_PROBE * PATH_CM), PATH_CM, PROBE_NM, PROBE_MW_CM2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    a = photo_rate_ratio(gate_for(1.0), CONTROL_NM)
    print(f"光反応の速さの比 a = {a:.3f}（D によらず一定）\n")

    r = np.linspace(0.0, R_MAX, 1201)  # 横軸 r = a·I_c/I_p [−]
    inputs = r / a * PROBE_MW_CM2  # 制御光の強さ [mW/cm²]

    header = (f"{'D':>4} | {'ON/OFF (sim)':>12} | {'ON/OFF (式)':>11} | {'ゲイン r単位':>11} | "
              f"{'ln10·D':>7} | {'ゲイン 実単位':>12} | {'ln10·D·a':>9} | 熱の影響")
    print(header)
    print("-" * 100)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for d in D_VALUES:
        gate = gate_for(d)
        out = transfer_curve(gate, CONTROL_NM, inputs, ROOM_TEMPERATURE_K) / PROBE_MW_CM2
        out_cold = transfer_curve(gate, CONTROL_NM, np.array([0.0, R_OFF / a * PROBE_MW_CM2]),
                                  ROOM_TEMPERATURE_K, include_thermal=False) / PROBE_MW_CM2
        est = not_estimate(r, d, 1.0)

        on_off_sim = out_cold[0] / out_cold[1]
        on_off_est = est[0] / not_estimate(R_OFF, d, 1.0)
        # 入力 0 での傾き（最大ゲイン）。曲がりが強いので、ごく小さな幅の差分で求める
        step_mw = R_STEP / a * PROBE_MW_CM2  # 差分の幅 [mW/cm²]
        y0, y1 = transfer_curve(gate, CONTROL_NM, np.array([0.0, step_mw]), ROOM_TEMPERATURE_K)
        gain_phys = abs(y1 - y0) / step_mw  # |d出力/d入力| [−]（どちらも mW/cm²）
        gain_r = gain_phys / a  # |d(出力/I_p)/dr| [−]
        thermal_shift = np.max(np.abs(out - est))  # 熱ありのシミュレーションと式の差の最大 [−]

        print(f"{d:>4.1f} | {on_off_sim:>12.1f} | {on_off_est:>11.1f} | {gain_r:>11.2f} | "
              f"{np.log(10) * d:>7.2f} | {gain_phys:>12.2f} | {np.log(10) * d * a:>9.2f} | "
              f"{thermal_shift:.1e}")

        ax.plot(r, out, label=f"D = {d}  (ON/OFF = {on_off_sim:.0f})")
        ax.plot(r, est, ls=":", color="black", lw=0.8)

    ax.plot([], [], ls=":", color="black", lw=0.8, label="M2-01 estimate 10^(-D r/(1+r))")
    ax.axvline(R_OFF, color="gray", ls="--", lw=0.8)
    ax.text(R_OFF, 1.02, " input '1'", fontsize=7, color="gray")
    ax.set_xlim(0, R_MAX)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("input r = a * I_control / I_probe [-]")
    ax.set_ylabel("output I_out / I_probe [-]")
    ax.set_title("Optical NOT gate: steady-state transfer curve\n"
                 "(steepest at input 0 -> no threshold)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "m2_09_not_transfer.png", dpi=150)
    plt.close(fig)
    print(f"\n図を保存: {OUT_DIR / 'm2_09_not_transfer.png'}")


if __name__ == "__main__":
    main()
