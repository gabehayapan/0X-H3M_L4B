"""ビット列を1ビット化学メモリに順に書き込み、読み出す（M1-09 デモ用）。

1ビットごとの手順:
    1. 書き込む値に応じて光を当てる（1 → 書き込み光、0 → 消去光）
    2. 暗所で hold_s 秒待つ（熱で「1」が少しずつ消える）
    3. 読む（理想的な読み取り。read_pulse を与えると、読んだあとに読み取り光の副作用を加える）

前のビットの状態はリセットせずに次のビットへ引き継ぐ（実際のメモリと同じく、上書きで使う）。
"""

from dataclasses import dataclass

import numpy as np

from chemcomp.components.memory_bit import LightPulse, MemoryBit, ReadResult, dark


@dataclass
class SequenceResult:
    written: list[int]  # 書き込んだビット
    reads: list[ReadResult]  # 読み取り結果（ビットごと）

    @property
    def read_bits(self) -> list[int]:
        return [r.bit for r in self.reads]

    @property
    def accuracy(self) -> float:
        """正しく読めた割合 [0〜1]。"""
        if not self.written:
            return 1.0
        return float(np.mean(np.array(self.written) == np.array(self.read_bits)))

    def accuracy_for(self, value: int) -> float | None:
        """書き込んだ値が value（0 または 1）のビットだけの正解率。該当なしなら None。"""
        pairs = [(w, r) for w, r in zip(self.written, self.read_bits) if w == value]
        if not pairs:
            return None
        return float(np.mean([w == r for w, r in pairs]))


def random_bits(n: int, seed: int) -> list[int]:
    """再現できる 0/1 のランダム列（seed を固定する）。"""
    rng = np.random.default_rng(seed)
    return [int(b) for b in rng.integers(0, 2, size=n)]


def run_sequence(bit: MemoryBit, bits: list[int], write_pulse: LightPulse, erase_pulse: LightPulse,
                 hold_s: float, read_pulse: LightPulse | None = None) -> SequenceResult:
    """ビット列を1つずつ「書き込み → 保持 → 読み取り」する。bit の状態は進む。"""
    if any(b not in (0, 1) for b in bits):
        raise ValueError(f"ビットは 0 か 1 である必要がある: {bits}")
    reads = []
    for b in bits:
        bit.apply([write_pulse if b == 1 else erase_pulse])
        if hold_s > 0:
            bit.apply([dark(hold_s)])
        reads.append(bit.read())
        if read_pulse is not None:
            bit.apply([read_pulse])  # 読み取り光による副作用（M1-08）
    return SequenceResult(written=list(bits), reads=reads)
