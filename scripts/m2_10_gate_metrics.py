"""M2-10: ゲートの評価関数を、M2-09 の光 NOT ゲートに当てはめる。

入力（制御光）と出力（透過したプローブ光）は、どちらも mW/cm² のまま渡す（実単位）。
比較のため、しきい値のある理想的な NOT（ヒル式 n = 4）も同じ関数で評価する。

⚠️ 分子の ε・Φ は説明用の架空の値（M2-08 / M2-09 と同じ）。

実行:  uv run python scripts/m2_10_gate_metrics.py
確認:  光 NOT の最大ゲインが ln10·D·a（a ≈ 0.585）と一致し、最大になる入力が 0、しきい値「なし」。
       ヒル式 n = 4 は「あり」で、ノイズマージン NM_L / NM_H が出る
"""

import numpy as np

from chemcomp.components.memory_bit import SwitchParams
from chemcomp.components.optical_gate import OpticalGate, photo_rate_ratio, transfer_curve
from chemcomp.constants import ROOM_TEMPERATURE_K
from chemcomp.gate_metrics import GateMetrics, gate_metrics
from chemcomp.hill import hill_repression

# --- M2-09 と同じ光ゲート（架空の分子） ---
CONTROL_NM = 365.0  # 制御光（入力）の波長 [nm]。形Aだけが吸収する
PROBE_NM = 520.0  # プローブ光（出力）の波長 [nm]。形Bだけが吸収する
PROBE_MW_CM2 = 1.0  # プローブ光の強さ [mW/cm²]
PATH_CM = 1.0  # 層の厚さ [cm]
EPS_B_PROBE = 2.0e4  # プローブ波長での形Bのモル吸光係数 [M⁻¹cm⁻¹]
SWITCH = SwitchParams(
    barrier_ev=1.2,  # 対称時の障壁 [eV]
    asymmetry_ev=0.5,  # 形Bの不安定さ [eV]
    phi_ab=0.2,  # 量子収率 A→B [−]
    phi_ba=0.3,  # 量子収率 B→A [−]
    epsilon_a={CONTROL_NM: 2.5e4, PROBE_NM: 0.0},  # 形Aの ε [M⁻¹cm⁻¹]
    epsilon_b={CONTROL_NM: 0.0, PROBE_NM: EPS_B_PROBE},  # 形Bの ε [M⁻¹cm⁻¹]
)
D_VALUES = [0.5, 1.0, 2.0, 3.0]  # 形Bの吸光度 D = ε_B·c·l [−]
R_ON = 10.0  # 入力範囲の上限: r = a·I_c/I_p = 10（M2-09 の「入力 1」）[−]
N_POINTS = 4001  # 伝達曲線の点数 [−]

# --- 比較用: しきい値のある NOT（ヒル式、入力・出力とも最大値 1 にそろえた単位） ---
HILL_N = 4.0  # ヒル係数 [−]
HILL_K = 1.0  # しきい値 K [入力の単位]
HILL_X_MAX = 4.0  # 入力範囲の上限 [入力の単位]


def fmt(v: float | None, spec: str = ".3f") -> str:
    return "-" if v is None else format(v, spec)


def row(name: str, m: GateMetrics, expected_gain: float | None) -> str:
    exp = fmt(expected_gain, ".3f")
    return (f"{name:<18} | {m.max_gain:>7.3f} | {exp:>9} | {m.x_at_max_gain:>8.3f} | {m.on_off:>8.1f} | "
            f"{'NOT' if m.inverting else 'YES':>4} | {'あり' if m.has_threshold else 'なし':>4} | "
            f"{fmt(m.v_il):>6} | {fmt(m.v_ih):>6} | {fmt(m.nm_low):>6} | {fmt(m.nm_high):>6}")


def main() -> None:
    a = photo_rate_ratio(OpticalGate(SWITCH, 1e-5, PATH_CM, PROBE_NM, PROBE_MW_CM2), CONTROL_NM)
    inputs = np.linspace(0.0, R_ON / a * PROBE_MW_CM2, N_POINTS)  # 制御光の強さ [mW/cm²]
    print(f"光反応の速さの比 a = {a:.3f}、入力範囲 0〜{inputs[-1]:.2f} mW/cm²（プローブ {PROBE_MW_CM2} mW/cm²）\n")

    print(f"{'ゲート':<18} | {'ゲイン':>7} | {'期待値':>9} | {'最大の入力':>8} | {'ON/OFF':>8} | {'型':>4} | "
          f"{'しきい値':>4} | {'V_IL':>6} | {'V_IH':>6} | {'NM_L':>6} | {'NM_H':>6}")
    print("-" * 118)
    for d in D_VALUES:
        gate = OpticalGate(SWITCH, d / (EPS_B_PROBE * PATH_CM), PATH_CM, PROBE_NM, PROBE_MW_CM2)
        out = transfer_curve(gate, CONTROL_NM, inputs, ROOM_TEMPERATURE_K)  # [mW/cm²]
        m = gate_metrics(inputs, out)
        print(row(f"光 NOT  D = {d}", m, np.log(10.0) * d * a))  # 期待値 = ln10·D·a（M2-01）

    x = np.linspace(0.0, HILL_X_MAX, N_POINTS)
    print(row(f"ヒル NOT n = {HILL_N:g}", gate_metrics(x, hill_repression(x, HILL_K, HILL_N)), None))

    print("\n単位: 光 NOT の入力・出力・V_IL・V_IH・NM は mW/cm²。ヒル NOT は最大値 1 にそろえた単位")
    print("読み方: 光 NOT はゲインが入力 0 で最大になり、ゲイン > 1 の区間が端（入力 0）に接している")
    print("        → しきい値なし、ノイズマージンは定義できない。ヒル式 n = 4 は内側に区間があり、NM が出る")


if __name__ == "__main__":
    main()
