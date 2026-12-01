"""CRN データ構造のテスト（M2-03）。"""

import pytest

from chemcomp.crn import CRN, Reaction, Species, parse_side, rate_constant_unit, reaction


def test_display_matches_issue_example():
    # ISSUES.md M2-03 の完了条件そのもの
    assert str(reaction("A + B -> C", k=1.0)) == "A + B → C (k = 1.0 /M/s)"


@pytest.mark.parametrize("formula, order, unit", [
    ("-> X", 0, "M/s"),  # 一定の供給
    ("A -> B", 1, "/s"),
    ("A + B -> C", 2, "/M/s"),
    ("2X -> Y", 2, "/M/s"),  # 同じ化学種が2個でも2次
    ("2X + G -> G*", 3, "/M^2/s"),
    ("Y -> ∅", 1, "/s"),  # 分解
])
def test_order_and_unit(formula, order, unit):
    r = reaction(formula, k=1.0)
    assert r.order == order
    assert r.rate_unit == unit


def test_stoichiometry_parsing():
    assert parse_side("A + 2X") == {"A": 1, "X": 2}
    assert parse_side("X + X") == {"X": 2}  # 同じものが2回出たら足す
    assert parse_side("∅") == {}
    assert parse_side("") == {}


def test_display_of_special_cases():
    assert str(reaction("2X + G -> G*", k=5.0)) == "2X + G → G* (k = 5.0 /M^2/s)"
    assert str(reaction("-> Y", k=1e-6)) == "∅ → Y (k = 1e-06 M/s)"
    assert str(reaction("Y -> ", k=0.1, label="decay")) == "[decay] Y → ∅ (k = 0.1 /s)"
    assert str(reaction("A + B → C", k=1000)) == "A + B → C (k = 1000.0 /M/s)"  # "→" もそのまま使える


def test_catalyst_appears_on_both_sides():
    # X + G → X + Y: 触媒 X は両辺に出る（M2-02 §10）
    r = reaction("X + G -> X + Y", k=1.0)
    assert r.reactants == {"X": 1, "G": 1}
    assert r.products == {"X": 1, "Y": 1}
    assert r.species_names() == ["X", "G", "Y"]


def test_crn_collects_species_in_order():
    crn = CRN([reaction("A + B -> C", 1.0e3), reaction("C -> A + B", 0.1)])
    assert crn.species_names == ["A", "B", "C"]


def test_crn_keeps_given_species_and_descriptions():
    crn = CRN([reaction("X + Y -> X", 1.0)], species=[Species("Y", "出力"), Species("X", "入力")])
    assert crn.species_names == ["Y", "X"]  # 渡した順が優先
    assert crn.species[0].description == "出力"


def test_crn_str_lists_reactions():
    text = str(CRN([reaction("A -> B", 2.0)]))
    assert "化学種 (2): A, B" in text
    assert "1. A → B (k = 2.0 /s)" in text


@pytest.mark.parametrize("bad", [
    lambda: reaction("A + B", 1.0),  # 矢印がない
    lambda: reaction("A -> B -> C", 1.0),  # 矢印が2つ
    lambda: reaction("->", 1.0),  # 両辺とも空
    lambda: reaction("A -> B", -1.0),  # 負の速度定数
    lambda: Reaction({"A": 0}, {"B": 1}, 1.0),  # 個数が0
    lambda: Reaction({"A": 1.5}, {"B": 1}, 1.0),  # 個数が整数でない
    lambda: Species("A B"),  # 名前に空白
    lambda: CRN([], species=[Species("A"), Species("A")]),  # 名前の重複
])
def test_invalid_inputs_raise(bad):
    with pytest.raises(ValueError):
        bad()


def test_rate_constant_unit_rejects_negative_order():
    with pytest.raises(ValueError):
        rate_constant_unit(-1)
