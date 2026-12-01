"""化学反応ネットワーク（CRN）のデータ構造（M2-03）。

背景の式は RESEARCH_NOTES.md「M2-02」を参照。ここでは「何が何になるか」と速度定数を
データとして持つだけで、ODE は作らない（M2-04 で量論行列と反応速度から作る）。

    Species  : 化学種（名前と説明）
    Reaction : 反応（反応物・生成物とその個数、速度定数 k）
    CRN      : 化学種と反応の一覧

濃度の単位は M (= mol/L)、時間の単位は s。速度定数 k の単位は反応の次数で決まる:

    次数 0 (∅ → X)      : M/s
    次数 1 (A → B)      : /s
    次数 2 (A + B → C)  : /M/s
    次数 n              : /M^(n-1)/s
"""

from dataclasses import dataclass, field

ARROW = "→"  # 表示に使う矢印
EMPTY = "∅"  # 反応物・生成物がないことを表す記号（一定の供給・分解）


@dataclass(frozen=True)
class Species:
    """化学種。"""

    name: str  # 名前（例: "A", "X_in"）
    description: str = ""  # 説明（例: "入力信号"）

    def __post_init__(self) -> None:
        if not self.name or any(ch.isspace() for ch in self.name) or self.name in ("+", EMPTY):
            raise ValueError(f"化学種の名前が不正: {self.name!r}")


def rate_constant_unit(order: int) -> str:
    """反応の次数から速度定数 k の単位を返す（濃度 M、時間 s）。"""
    if order < 0:
        raise ValueError("次数は 0 以上")
    if order == 0:
        return "M/s"
    if order == 1:
        return "/s"
    if order == 2:
        return "/M/s"
    return f"/M^{order - 1}/s"


def _format_side(side: dict[str, int]) -> str:
    """{"A": 1, "X": 2} → "A + 2X"。空なら ∅。"""
    if not side:
        return EMPTY
    return " + ".join(name if n == 1 else f"{n}{name}" for name, n in side.items())


def _format_k(k: float) -> str:
    """1.0 → "1.0", 1000 → "1000.0", 1e-6 → "1e-06"（小数点のない表示を避ける）。"""
    s = f"{k:g}"
    return s if any(ch in s for ch in ".en") else s + ".0"


@dataclass(frozen=True)
class Reaction:
    """反応 1 本。

    reactants / products は {化学種の名前: 個数（量論係数）}。
    例: 2X + G → G*  は reactants={"X": 2, "G": 1}, products={"G*": 1}
    """

    reactants: dict[str, int]  # 反応物と個数
    products: dict[str, int]  # 生成物と個数
    k: float  # 速度定数（単位は次数で決まる。rate_unit を参照）
    label: str = ""  # 反応の名前（例: "binding"）

    def __post_init__(self) -> None:
        if not self.reactants and not self.products:
            raise ValueError("反応物も生成物もない反応は作れない")
        for side in (self.reactants, self.products):
            for name, n in side.items():
                Species(name)  # 名前のチェック
                if not isinstance(n, int) or n <= 0:
                    raise ValueError(f"個数は正の整数: {name}={n!r}")
        if self.k < 0:
            raise ValueError(f"速度定数は 0 以上: k={self.k}")

    @property
    def order(self) -> int:
        """反応の次数 = 反応物の個数の合計（質量作用則）。"""
        return sum(self.reactants.values())

    @property
    def rate_unit(self) -> str:
        """速度定数 k の単位。"""
        return rate_constant_unit(self.order)

    def species_names(self) -> list[str]:
        """この反応に出てくる化学種の名前（反応物 → 生成物の順、重複なし）。"""
        return list(dict.fromkeys([*self.reactants, *self.products]))

    def __str__(self) -> str:
        text = f"{_format_side(self.reactants)} {ARROW} {_format_side(self.products)} " \
               f"(k = {_format_k(self.k)} {self.rate_unit})"
        return f"[{self.label}] {text}" if self.label else text


def parse_side(text: str) -> dict[str, int]:
    """ "A + 2X" → {"A": 1, "X": 2}。"∅" や空文字は {}。同じ化学種が2回出たら個数を足す。"""
    text = text.strip()
    if text in ("", EMPTY, "0"):
        return {}
    side: dict[str, int] = {}
    for term in text.split("+"):
        term = term.strip()
        digits = len(term) - len(term.lstrip("0123456789"))
        n = int(term[:digits]) if digits else 1
        name = term[digits:].strip()
        Species(name)  # 名前のチェック
        side[name] = side.get(name, 0) + n
    return side


def reaction(formula: str, k: float, label: str = "") -> Reaction:
    """文字列から反応を作る。矢印は "->" か "→"。

    例: reaction("A + B -> C", k=1.0e3)   # 2次反応、k [/M/s]
        reaction("-> X", k=1e-6)           # 一定の供給（0次）、k [M/s]
    """
    normalized = formula.replace("->", ARROW)
    if normalized.count(ARROW) != 1:
        raise ValueError(f"矢印がちょうど1つ必要: {formula!r}")
    left, right = normalized.split(ARROW)
    return Reaction(parse_side(left), parse_side(right), k, label)


@dataclass
class CRN:
    """化学反応ネットワーク = 化学種と反応の一覧。

    species を省略すると、反応に出てくる順に自動で作る。
    説明を付けたい化学種だけ先に渡してもよい（足りない分は自動で追加）。
    """

    reactions: list[Reaction]
    species: list[Species] = field(default_factory=list)

    def __post_init__(self) -> None:
        names = [s.name for s in self.species]
        if len(names) != len(set(names)):
            raise ValueError(f"化学種の名前が重複している: {names}")
        for r in self.reactions:
            for name in r.species_names():
                if name not in names:
                    names.append(name)
                    self.species.append(Species(name))

    @property
    def species_names(self) -> list[str]:
        """化学種の名前（この順番が、M2-04 で作る濃度ベクトルの並びになる）。"""
        return [s.name for s in self.species]

    def __str__(self) -> str:
        lines = [f"化学種 ({len(self.species)}): " + ", ".join(self.species_names)]
        lines += [f"  {i + 1}. {r}" for i, r in enumerate(self.reactions)]
        return "\n".join(lines)
