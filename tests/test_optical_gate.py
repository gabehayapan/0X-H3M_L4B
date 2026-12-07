"""光ゲート部品（M2-08）の検算テスト。"""

import numpy as np
import pytest

from chemcomp.components.memory_bit import LightPulse, SwitchParams, dark, simulate_bit
from chemcomp.components.optical_gate import (
    OpticalGate,
    gate_rates,
    output_intensity,
    probe_transmittance,
    simulate_gate,
    steady_state_p_b,
)
from chemcomp.constants import ROOM_TEMPERATURE_K
from chemcomp.photo import absorption_cross_section_cm2, photon_flux_per_cm2_s

CONTROL_NM = 365.0  # 制御光の波長 [nm]（形Aだけが吸収）
PROBE_NM = 520.0  # プローブ光の波長 [nm]（形Bだけが吸収）
CONC_M = 5.0e-5  # 濃度 [M]
PATH_CM = 1.0  # 厚さ [cm]
EPS_B_PROBE = 2.0e4  # プローブ波長での形Bの ε [M⁻¹cm⁻¹] → D = ε_B·c·l = 1


def make_switch(eps_a_probe: float = 0.0) -> SwitchParams:
    return SwitchParams(
        barrier_ev=1.2, asymmetry_ev=0.5, phi_ab=0.2, phi_ba=0.3,
        epsilon_a={CONTROL_NM: 2.5e4, PROBE_NM: eps_a_probe},
        epsilon_b={CONTROL_NM: 0.0, PROBE_NM: EPS_B_PROBE},
    )


def make_gate(probe_mw: float = 1.0, eps_a_probe: float = 0.0) -> OpticalGate:
    return OpticalGate(make_switch(eps_a_probe), CONC_M, PATH_CM, PROBE_NM, probe_mw)


def control(mw: float, duration_s: float = 100.0) -> LightPulse:
    return LightPulse(CONTROL_NM, mw, duration_s, "control")


def test_output_at_p_b_0_and_1_matches_beer_lambert():
    # 形Aもプローブを少し吸収する場合: T(0) = 10^(−ε_A·c·l), T(1) = 10^(−ε_B·c·l)
    gate = make_gate(probe_mw=2.0, eps_a_probe=2.0e3)
    assert probe_transmittance(gate, 0.0) == pytest.approx(10 ** (-2.0e3 * CONC_M * PATH_CM))  # 0.794
    assert probe_transmittance(gate, 1.0) == pytest.approx(10 ** (-1.0))  # D = 1 → 0.1
    assert output_intensity(gate, 1.0) == pytest.approx(2.0 * 0.1)


def test_steady_state_matches_m2_01_formula():
    # 熱を無視し、制御光は形Aだけ・プローブは形Bだけが吸収するとき p_B = r/(1+r)
    # r = (σ_A(λc)·Φ_AB·F_c) / (σ_B(λp)·Φ_BA·F_p)
    gate = make_gate(probe_mw=1.0)
    sw = gate.switch
    for control_mw in [0.1, 1.0, 10.0]:
        num = absorption_cross_section_cm2(sw.epsilon_a[CONTROL_NM]) * sw.phi_ab \
            * photon_flux_per_cm2_s(control_mw, CONTROL_NM)
        den = absorption_cross_section_cm2(sw.epsilon_b[PROBE_NM]) * sw.phi_ba \
            * photon_flux_per_cm2_s(1.0, PROBE_NM)
        r = num / den
        p = steady_state_p_b(gate, control(control_mw), ROOM_TEMPERATURE_K, include_thermal=False)
        assert p == pytest.approx(r / (1.0 + r), rel=1e-9)


def test_simulation_converges_to_steady_state():
    gate = make_gate()
    c = control(1.0, duration_s=200.0)
    trace = simulate_gate(gate, [c], ROOM_TEMPERATURE_K)
    assert trace.step_end_p_b[-1] == pytest.approx(steady_state_p_b(gate, c, ROOM_TEMPERATURE_K), abs=1e-6)
    assert trace.output_mw_cm2[-1] == pytest.approx(output_intensity(gate, trace.p_b[-1]))


def test_not_gate_brighter_control_gives_darker_output():
    # NOT の向き: 制御光（入力）が強いほど透過光（出力）が弱い
    gate = make_gate()
    outputs = [output_intensity(gate, steady_state_p_b(gate, control(mw), ROOM_TEMPERATURE_K))
               for mw in [0.0, 0.3, 1.0, 3.0, 10.0]]
    assert np.all(np.diff(outputs) < 0)


def test_probe_alone_erases_the_layer():
    # 制御光を切ると、プローブ光の光反応（B→A）で p_B が下がり、出力が明るく戻る
    gate = make_gate()
    trace = simulate_gate(gate, [control(10.0, 100.0), dark(100.0, "probe only")], ROOM_TEMPERATURE_K)
    p_on, p_off = trace.step_end_p_b
    assert p_on > 0.5 > p_off
    assert trace.output_mw_cm2[-1] > trace.output_mw_cm2[len(trace.t) // 2]


def test_no_light_reduces_to_memory_bit_thermal_decay():
    # プローブ 0・制御光なしでは熱だけ → M1-07 の simulate_bit（暗所）と一致する
    gate = make_gate(probe_mw=0.0)
    trace = simulate_gate(gate, [dark(500.0)], ROOM_TEMPERATURE_K, p_b0=0.9)
    ref = simulate_bit(gate.switch, [dark(500.0)], ROOM_TEMPERATURE_K, p_b0=0.9)
    assert trace.p_b == pytest.approx(ref.p_b, abs=1e-9)


def test_rates_add_control_and_probe_contributions():
    gate = make_gate()
    both = gate_rates(gate, control(1.0), ROOM_TEMPERATURE_K, include_thermal=False)
    only_probe = gate_rates(gate, dark(100.0), ROOM_TEMPERATURE_K, include_thermal=False)
    assert only_probe.k_ab == pytest.approx(0.0, abs=1e-15)  # 形Aはプローブを吸収しない
    assert both.k_ba == pytest.approx(only_probe.k_ba)  # 形Bは制御光を吸収しない
    assert both.k_ab > 0


def test_invalid_gate_rejected():
    with pytest.raises(ValueError):
        OpticalGate(make_switch(), CONC_M, 0.0, PROBE_NM, 1.0)


# ---------- M2-09: 伝達曲線 ----------

from chemcomp.components.optical_gate import not_estimate, photo_rate_ratio, transfer_curve  # noqa: E402


def test_transfer_curve_matches_m2_01_estimate():
    # 熱なし・形Aはプローブを吸わない → M2-01 の式 I_p·10^(−D·r/(1+r)) とぴったり一致する
    gate = make_gate(probe_mw=1.0)
    a = photo_rate_ratio(gate, CONTROL_NM)
    inputs = np.array([0.0, 0.1, 1.0, 3.0, 10.0])
    out = transfer_curve(gate, CONTROL_NM, inputs, ROOM_TEMPERATURE_K, include_thermal=False)
    assert out == pytest.approx(1.0 * not_estimate(inputs / 1.0, 1.0, a), rel=1e-9)


def test_transfer_curve_is_decreasing_from_full_probe():
    gate = make_gate(probe_mw=1.0)
    out = transfer_curve(gate, CONTROL_NM, np.linspace(0.0, 10.0, 21), ROOM_TEMPERATURE_K,
                         include_thermal=False)
    assert out[0] == pytest.approx(1.0)  # 入力 0 → p_B = 0 → プローブがそのまま通る
    assert np.all(np.diff(out) < 0)  # NOT: 入力が強いほど暗い


def test_on_off_ratios_reproduce_m2_01_table():
    # 入力 0 と、プローブの 10 倍の入力での出力の比（a = 1）
    expected = {0.5: 2.8, 1.0: 8.1, 2.0: 66.0, 3.0: 534.0}
    for d, ratio in expected.items():
        on, off = not_estimate(np.array([0.0, 10.0]), d, a=1.0)
        assert on / off == pytest.approx(ratio, rel=0.02)


def test_max_gain_is_ln10_times_d_times_a_at_zero_input():
    # 傾きの大きさは入力 0 で最大になり、その値は ln(10)·D·a（しきい値がない）
    for d in [0.5, 1.0, 2.0, 3.0]:
        for a in [0.5, 1.0, 2.0]:
            x = np.linspace(0.0, 10.0, 200001)
            slope = np.abs(np.gradient(not_estimate(x, d, a), x))
            assert np.argmax(slope) == 0
            assert slope[0] == pytest.approx(np.log(10.0) * d * a, rel=1e-3)


def test_photo_rate_ratio_definition():
    # a = k_ph(制御光 1 mW/cm²) / k_ph(プローブ 1 mW/cm²)
    gate = make_gate(probe_mw=1.0)
    by_control = gate_rates(gate, control(1.0), ROOM_TEMPERATURE_K, include_thermal=False).k_ab
    by_probe = gate_rates(gate, dark(100.0), ROOM_TEMPERATURE_K, include_thermal=False).k_ba
    assert photo_rate_ratio(gate, CONTROL_NM) == pytest.approx(by_control / by_probe)


def test_simulated_on_off_by_concentration_reproduces_m2_01_table():
    # D を濃度で変える（ε 固定 → a は一定）。入力 r = 10 にあたる制御光で、シミュレーションの ON/OFF 比が表と一致する
    expected = {0.5: 2.8, 1.0: 8.1, 2.0: 66.0, 3.0: 534.0}
    for d, ratio in expected.items():
        gate = OpticalGate(make_switch(), d / (EPS_B_PROBE * PATH_CM), PATH_CM, PROBE_NM, 1.0)
        a = photo_rate_ratio(gate, CONTROL_NM)
        on, off = transfer_curve(gate, CONTROL_NM, np.array([0.0, 10.0 / a]), ROOM_TEMPERATURE_K,
                                 include_thermal=False)
        assert on / off == pytest.approx(ratio, rel=0.02)
