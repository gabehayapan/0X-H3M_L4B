"""M2-05: CRN シミュレータで A + B ⇄ C を解き、時系列と保存量を確認する。

実行:  uv run python scripts/m2_05_crn_simulate.py
出力:  outputs/figures/m2_05_crn_simulate.png
確認:  表の「[A]+[C]」「[B]+[C]」の列が、どの時刻でも初期値（1.000e-03, 5.000e-04）のままであること
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from chemcomp.crn import CRN, reaction
from chemcomp.crn_sim import conserved_quantities, simulate

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"

CRN_BINDING = CRN([
    reaction("A + B -> C", k=1.0e3, label="binding"),  # [/M/s]
    reaction("C -> A + B", k=0.1, label="unbinding"),  # [/s]
])
INITIAL = {"A": 1.0e-3, "B": 5.0e-4}  # 初期濃度 [M]（1 mM と 0.5 mM）
T_END_S = 30.0  # 観察時間 [s]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(CRN_BINDING, "\n")
    res = simulate(CRN_BINDING, INITIAL, T_END_S)

    print(f"{'t [s]':>6} | {'[A] [M]':>10} | {'[B] [M]':>10} | {'[C] [M]':>10} | {'[A]+[C]':>10} | {'[B]+[C]':>10}")
    print("-" * 72)
    for i in range(0, len(res.t), 40):
        a, b, c = res.of("A")[i], res.of("B")[i], res.of("C")[i]
        print(f"{res.t[i]:>6.1f} | {a:>10.3e} | {b:>10.3e} | {c:>10.3e} | {a + c:>10.3e} | {b + c:>10.3e}")

    w = conserved_quantities(CRN_BINDING)
    print(f"\n保存量の数（null_space で自動検出）: {w.shape[0]}")

    fig, ax = plt.subplots(figsize=(6, 4))
    for name in res.species_names:
        ax.plot(res.t, res.of(name) * 1e3, label=f"[{name}]")  # [M] → [mM]
    ax.plot(res.t, (res.of("A") + res.of("C")) * 1e3, "k--", lw=0.8, label="[A]+[C] (conserved)")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("concentration [mM]")
    ax.set_title("A + B <-> C  (k_on = 1e3 /M/s, k_off = 0.1 /s)")
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "m2_05_crn_simulate.png", dpi=150)
    plt.close(fig)
    print(f"図を保存: {OUT_DIR / 'm2_05_crn_simulate.png'}")


if __name__ == "__main__":
    main()
