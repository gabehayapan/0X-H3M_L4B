"""M2-03: CRN のデータ構造で、M2-02 の解説ノートの例を定義して表示する。

実行:  uv run python scripts/m2_03_crn_display.py
確認:  各反応の k の単位が次数どおり（1次 /s、2次 /M/s、0次 M/s …）になっていること
"""

from chemcomp.crn import CRN, Species, reaction

EXAMPLES = {
    "例1: A → B（1次反応）": CRN([
        reaction("A -> B", k=0.1),  # [/s]
    ]),
    "例3: A + B ⇄ C（行きと帰り）": CRN([
        reaction("A + B -> C", k=1.0e3, label="binding"),  # [/M/s]
        reaction("C -> A + B", k=0.1, label="unbinding"),  # [/s]
    ]),
    "練習問題: X + Y → Z → W": CRN([
        reaction("X + Y -> Z", k=1.0e3),  # [/M/s]
        reaction("Z -> W", k=0.5),  # [/s]
    ]),
    "落とし穴: 2X → Y": CRN([
        reaction("2X -> Y", k=1.0e3),  # [/M/s]（1回の反応で X は2個減る）
    ]),
    "ゲートの材料（M2-02 §10）": CRN(
        [
            reaction("X + G -> X + Y", k=1.0e4, label="catalysis"),  # [/M/s] X は減らない（触媒）
            reaction("X + Y -> X", k=1.0e4, label="inhibition"),  # [/M/s] X が Y を壊す
            reaction("-> Y", k=1.0e-6, label="supply"),  # [M/s] 一定の供給
            reaction("Y -> ", k=1.0e-2, label="decay"),  # [/s] 分解
            reaction("2X + G -> G*", k=1.0e7, label="cooperative"),  # [/M^2/s] 協同的な結合
        ],
        species=[Species("X", "入力"), Species("Y", "出力")],
    ),
}


def main() -> None:
    for title, crn in EXAMPLES.items():
        print(f"=== {title} ===")
        print(crn)
        print()


if __name__ == "__main__":
    main()
