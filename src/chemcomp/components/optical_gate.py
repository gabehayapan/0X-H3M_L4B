"""光ゲート部品（M2-08）: 制御光で分子スイッチの層の p_B を変え、プローブ光の透過を出力にする。

    入力 = 制御光（波長・強さの時間変化。LightPulse の列）
    状態 = 層の p_B（形Bの割合。薄い層の近似で、層の中で一様）
    出力 = 層を通り抜けたプローブ光の強さ [mW/cm²]（プローブの波長だけを測る）

プローブ光は「電源」にあたり、ゲートが動いている間ずっと当たっている。
プローブ光自身も分子に吸収されて光反応を起こすので、その寄与も速度に入れる（M2-01 の NOT ゲートの前提）。

速度定数（各区間で一定）:
    k_AB = k_th,AB + k_ph,AB(制御光) + k_ph,AB(プローブ光)
    k_BA = k_th,BA + k_ph,BA(制御光) + k_ph,BA(プローブ光)
光ごとの寄与は memory_bit.rates_for_pulse で計算し（熱の分を引いて光だけを取り出す）、
時間発展は kinetics.simulate_protocol で区間をつないで解く（M1-05, M1-07 の再利用）。

出力:
    I_out(t) = I_probe × 10^(−(ε_A(λp)·(1 − p_B) + ε_B(λp)·p_B)·c·l)      （optics.transmitted_intensity, M2-07）

近似: 薄い層（光が奥まで同じ強さで届き、p_B は層の中で一様）。D が大きいときのずれは M2-11 で扱う。
"""

from dataclasses import dataclass

import numpy as np

from chemcomp.components.memory_bit import LightPulse, SwitchParams, dark, rates_for_pulse
from chemcomp.kinetics import Rates, Segment, simulate_protocol
from chemcomp.optics import transmittance, transmitted_intensity
from chemcomp.photo import photo_rate_per_s

UNIT_INTENSITY_MW_CM2 = 1.0  # a を「光の強さ 1 mW/cm² あたり」で比べるための基準 [mW/cm²]
STEADY_DURATION_S = 1.0  # 定常状態の計算でパルスに入れる長さ [s]（定常値は長さによらない。LightPulse の検証用）


@dataclass(frozen=True)
class OpticalGate:
    """光ゲート1個の構成（分子の性質 ＋ 層 ＋ プローブ光）。"""

    switch: SwitchParams  # 分子の性質（ε は制御光とプローブ光の両方の波長で定義しておく）
    concentration_m: float  # 分子スイッチの濃度（形A＋形B）[M]
    path_cm: float  # 層の厚さ [cm]
    probe_wavelength_nm: float  # プローブ光の波長 [nm]（出力として測る波長）
    probe_intensity_mw_cm2: float  # プローブ光の強さ [mW/cm²]

    def __post_init__(self) -> None:
        if self.concentration_m < 0 or self.path_cm <= 0:
            raise ValueError("濃度 ≥ 0、厚さ > 0 が必要")
        if self.probe_intensity_mw_cm2 < 0:
            raise ValueError("プローブ光の強さは 0 以上が必要")

    def probe_pulse(self, duration_s: float) -> LightPulse:
        """プローブ光を、ある区間の長さの LightPulse として表す。"""
        return LightPulse(self.probe_wavelength_nm, self.probe_intensity_mw_cm2, duration_s, "probe")


@dataclass
class GateTrace:
    t: np.ndarray  # 時刻 [s]
    p_b: np.ndarray  # 形Bの割合 [−]
    output_mw_cm2: np.ndarray  # 透過したプローブ光の強さ [mW/cm²]
    step_end_p_b: list[float]  # 各制御パルスの終わりの p_B [−]


def _photo_only(params: SwitchParams, pulse: LightPulse, thermal: Rates, temperature_k: float) -> Rates:
    """1本の光による光反応の速度だけを取り出す（rates_for_pulse は熱を含むので引く）[1/s]。"""
    if pulse.intensity_mw_cm2 == 0:
        return Rates(k_ab=0.0, k_ba=0.0)
    total = rates_for_pulse(params, pulse, temperature_k)
    return Rates(k_ab=total.k_ab - thermal.k_ab, k_ba=total.k_ba - thermal.k_ba)


def gate_rates(gate: OpticalGate, control: LightPulse, temperature_k: float,
               include_thermal: bool = True) -> Rates:
    """制御光とプローブ光を同時に当てている区間の速度定数 [1/s]。"""
    thermal = rates_for_pulse(gate.switch, dark(control.duration_s), temperature_k)
    by_control = _photo_only(gate.switch, control, thermal, temperature_k)
    by_probe = _photo_only(gate.switch, gate.probe_pulse(control.duration_s), thermal, temperature_k)
    k_ab = by_control.k_ab + by_probe.k_ab
    k_ba = by_control.k_ba + by_probe.k_ba
    if include_thermal:
        k_ab += thermal.k_ab
        k_ba += thermal.k_ba
    return Rates(k_ab=k_ab, k_ba=k_ba)


def output_intensity(gate: OpticalGate, p_b: np.ndarray | float) -> np.ndarray | float:
    """層の p_B に対する出力（透過したプローブ光の強さ）[mW/cm²]。"""
    lam = gate.probe_wavelength_nm
    return transmitted_intensity(gate.probe_intensity_mw_cm2, gate.switch.epsilon_a[lam],
                                 gate.switch.epsilon_b[lam], p_b, gate.concentration_m, gate.path_cm)


def probe_transmittance(gate: OpticalGate, p_b: np.ndarray | float) -> np.ndarray | float:
    """プローブ波長での層の透過率 [−]。"""
    lam = gate.probe_wavelength_nm
    return transmittance(gate.switch.epsilon_a[lam], gate.switch.epsilon_b[lam], p_b,
                         gate.concentration_m, gate.path_cm)


def steady_state_p_b(gate: OpticalGate, control: LightPulse, temperature_k: float,
                     include_thermal: bool = True) -> float:
    """制御光を当て続けたときに落ち着く p_B（光定常状態）[−]。"""
    return gate_rates(gate, control, temperature_k, include_thermal).p_b_equilibrium


def transfer_curve(gate: OpticalGate, control_nm: float, inputs_mw_cm2: np.ndarray,
                   temperature_k: float, include_thermal: bool = True) -> np.ndarray:
    """伝達曲線（M2-09）: 制御光（入力）の強さごとの、定常状態の出力 [mW/cm²]。

    入力ごとに光定常状態の p_B を求め、そのときのプローブの透過光を出力とする。
    """
    inputs = np.asarray(inputs_mw_cm2, dtype=float)
    p_b = [steady_state_p_b(gate, LightPulse(control_nm, float(x), STEADY_DURATION_S, "control"),
                            temperature_k, include_thermal) for x in inputs]
    return np.asarray(output_intensity(gate, np.array(p_b)))


def photo_rate_ratio(gate: OpticalGate, control_nm: float) -> float:
    """M2-01 の a [−]: 同じ強さ (mW/cm²) の制御光とプローブ光で、A→B と B→A の光反応の速さの比。

        a = (σ_A(λc)·Φ_AB·F_c) / (σ_B(λp)·Φ_BA·F_p)     （F は同じ mW/cm² での光子フラックス）

    制御光を形Aだけが、プローブ光を形Bだけが吸収するとき、熱を無視した定常状態は
    p_B = r/(1 + r), r = a·(I_制御 / I_プローブ) になる。
    """
    lam_p = gate.probe_wavelength_nm
    k_control = photo_rate_per_s(gate.switch.epsilon_a[control_nm], gate.switch.phi_ab,
                                 UNIT_INTENSITY_MW_CM2, control_nm)  # [1/s]
    k_probe = photo_rate_per_s(gate.switch.epsilon_b[lam_p], gate.switch.phi_ba,
                               UNIT_INTENSITY_MW_CM2, lam_p)  # [1/s]
    return k_control / k_probe


def not_estimate(input_ratio: np.ndarray | float, absorbance_d: float, a: float) -> np.ndarray | float:
    """M2-01 の見積もり式（薄い層・熱なし・ε_A(λp) = 0）: 出力 / I_プローブ [−]。

        出力 / I_p = 10^(−D·r/(1 + r)),   r = a·(I_制御 / I_p)

    入力 0 での傾き（最大ゲイン）は ln(10)·D·a。
    """
    r = a * np.asarray(input_ratio, dtype=float)
    return 10.0 ** (-absorbance_d * r / (1.0 + r))


def simulate_gate(gate: OpticalGate, controls: list[LightPulse], temperature_k: float,
                  p_b0: float = 0.0, points_per_step: int = 200,
                  include_thermal: bool = True) -> GateTrace:
    """制御光の列を順に当てたときの p_B(t) と出力(t)。プローブ光は全区間で当たっている。

    制御光を切る区間は memory_bit.dark() で表す（プローブだけが当たる）。
    """
    if not 0.0 <= p_b0 <= 1.0:
        raise ValueError(f"p_b0 は 0〜1 である必要がある: {p_b0}")
    segments = [Segment(c.label, c.duration_s, gate_rates(gate, c, temperature_k, include_thermal))
                for c in controls]
    t, p_b, ends = simulate_protocol(p_b0, segments, points_per_segment=points_per_step)
    return GateTrace(t=t, p_b=p_b, output_mw_cm2=np.asarray(output_intensity(gate, p_b)),
                     step_end_p_b=ends)
