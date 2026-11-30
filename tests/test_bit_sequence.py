"""ビット列の書き込み・読み出し（M1-09）の検算テスト。"""

import pytest

from chemcomp.components.bit_sequence import random_bits, run_sequence
from chemcomp.components.memory_bit import LightPulse, MemoryBit, ReadoutConfig, SwitchParams
from chemcomp.constants import ROOM_TEMPERATURE_K

# M1-05 / M1-08 と同じ架空の分子
PARAMS = SwitchParams(
    barrier_ev=1.2, asymmetry_ev=0.5, phi_ab=0.20, phi_ba=0.30,
    epsilon_a={365.0: 2.5e4, 450.0: 5.0e2}, epsilon_b={365.0: 2.0e3, 450.0: 1.5e3},
)
WRITE = LightPulse(365.0, 10.0, 10.0, "write")  # 紫外 10 mW/cm² × 10 s
ERASE = LightPulse(450.0, 30.0, 30.0, "erase")  # 可視 30 mW/cm² × 30 s


def new_bit() -> MemoryBit:
    return MemoryBit(PARAMS, ROOM_TEMPERATURE_K, ReadoutConfig(365.0))


def test_random_bits_reproducible():
    assert random_bits(20, seed=1) == random_bits(20, seed=1)
    assert set(random_bits(200, seed=1)) == {0, 1}


def test_short_hold_reads_everything_correctly():
    # 保持 10 s は「1」が消えるまで（約1,500 s）よりずっと短いので全部正しく読める
    bits = [1, 0, 1, 1, 0, 0, 1, 0]
    result = run_sequence(new_bit(), bits, WRITE, ERASE, hold_s=10.0)
    assert result.read_bits == bits
    assert result.accuracy == 1.0


def test_very_long_hold_loses_all_ones():
    # 保持 1e5 s（約28時間）では熱で「1」が全部消える。「0」は 0 のまま
    bits = [1, 0, 1, 0, 0]
    result = run_sequence(new_bit(), bits, WRITE, ERASE, hold_s=1e5)
    assert result.read_bits == [0, 0, 0, 0, 0]
    assert result.accuracy_for(1) == 0.0
    assert result.accuracy_for(0) == 1.0
    assert result.accuracy == pytest.approx(3 / 5)


def test_overwrite_without_reset():
    # 「1」の直後に「0」を書いても、消去光で正しく 0 になる（前の状態を引き継いで上書き）
    result = run_sequence(new_bit(), [1, 0, 1], WRITE, ERASE, hold_s=0.0)
    assert result.read_bits == [1, 0, 1]
    assert result.reads[1].p_b < 0.5 < result.reads[2].p_b


def test_read_pulse_disturbs_state():
    # 読み取り光（365 nm）は形Bを増やす向きに働くので、読んだ後の p_B は読む前より上がる
    bit = new_bit()
    run_sequence(bit, [0], WRITE, ERASE, hold_s=0.0)
    p_before = bit.p_b
    run_sequence(bit, [], WRITE, ERASE, hold_s=0.0)  # 何もしない
    assert bit.p_b == p_before
    bit2 = new_bit()
    run_sequence(bit2, [0], WRITE, ERASE, hold_s=0.0, read_pulse=LightPulse(365.0, 0.1, 0.1, "read"))
    assert bit2.p_b > p_before


def test_invalid_bit_rejected():
    with pytest.raises(ValueError):
        run_sequence(new_bit(), [2], WRITE, ERASE, hold_s=1.0)
