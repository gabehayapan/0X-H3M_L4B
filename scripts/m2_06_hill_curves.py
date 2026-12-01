"""M2-06: ヒル係数 n が大きいほど、0 と 1 がはっきり分かれることを図で示す。

左: n = 1, 2, 4, 8 の S字（横軸は入力 x/K の対数）。n = 2 には、協同的な結合
    2X + G ⇄ G* を CRN シミュレータで解いた定常状態の点を重ねる（式とシミュレーションの一致）
右: 出力を 10% → 90% に切り替えるのに必要な入力の倍率（= 81^(1/n)）

実行:  uv run python scripts/m2_06_hill_curves.py
出力:  outputs/figures/m2_06_hill_curves.png
確認:  表の「10%→90% の倍率」が n=1 で 81、n=2 で 9、n=4 で 3。CRN の点が n=2 の線に乗っている
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from chemcomp.crn import CRN, reaction
from chemcomp.crn_sim import simulate
from chemcomp.hill import binding_k_half, hill_activation, max_slope, switch_ratio

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"

HILL_NS = [1, 2, 4, 8]  # 比べるヒル係数 [−]
LOW, HIGH = 0.1, 0.9  # 出力がこれ以下なら「0」、これ以上なら「1」と読む [−]

# --- 協同的な結合 2X + G ⇄ G* の例（n = 2） ---
K_ON = 1.0e6  # 結合の速度定数 [/M²/s]
K_OFF = 1.0  # 解離の速度定数 [/s]   → K_d = 1e-6 M²、K = 1 mM
G_TOTAL_M = 1.0e-7  # 受け手 G の総量 [M]（X より十分少なく、X がほぼ減らない）
T_END_S = 50.0  # 定常状態になるまでの時間 [s]（緩和の時定数は 1 s 以下）


def crn_points(k_half: float) -> tuple[np.ndarray, np.ndarray]:
    """2X + G ⇄ G* を解き、定常状態の [G*]/[G]_total を入力 x ごとに返す。"""
    crn = CRN([reaction("2X + G -> Gs", k=K_ON), reaction("Gs -> 2X + G", k=K_OFF)])
    xs = k_half * np.logspace(-1, 1, 9)  # 入力濃度 [M]（K の 0.1〜10 倍）
    fractions = [simulate(crn, dict(X=x, G=G_TOTAL_M), T_END_S).final()["Gs"] / G_TOTAL_M for x in xs]
    return xs / k_half, np.array(fractions)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    k_half = binding_k_half(K_ON, K_OFF, n=2)

    print(f"{'n':>3} | {'10%→90% の倍率':>14} | {'最大の傾き':>10} | ゲイン>1?")
    print("-" * 46)
    for n in HILL_NS:
        s = max_slope(n)
        print(f"{n:>3} | {switch_ratio(n, LOW, HIGH):>14.2f} | {s:>10.3f} | {'yes' if s > 1 else 'no'}")
    print(f"\n協同的な結合 2X + G ⇄ G*: K_d = {K_OFF / K_ON:.1e} M²  →  K = {k_half * 1e3:.2f} mM")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [2, 1]})

    u = np.logspace(-2, 2, 400)  # 入力 x/K [−]
    for n in HILL_NS:
        ax1.semilogx(u, hill_activation(u, 1.0, n), label=f"n = {n}")
    u_crn, f_crn = crn_points(k_half)
    ax1.semilogx(u_crn, f_crn, "ko", ms=5, label="CRN: 2X + G <-> G* (n = 2)")
    ax1.axhspan(0, LOW, color="gray", alpha=0.15)
    ax1.axhspan(HIGH, 1, color="gold", alpha=0.2)
    ax1.text(0.011, 0.03, "read as 0", fontsize=8)
    ax1.text(0.011, 0.93, "read as 1", fontsize=8)
    ax1.set_xlabel("input x / K [-] (log scale)")
    ax1.set_ylabel("output f(x) [-]")
    ax1.set_title("Hill response: larger n = sharper switch")
    ax1.legend(fontsize=8, loc="center left")

    ns = np.linspace(1, 8, 200)
    ax2.semilogy(ns, [switch_ratio(n, LOW, HIGH) for n in ns], color="black")
    for n in HILL_NS:
        ax2.plot(n, switch_ratio(n, LOW, HIGH), "o")
        ax2.annotate(f"x{switch_ratio(n, LOW, HIGH):.1f}", (n, switch_ratio(n, LOW, HIGH)),
                     textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax2.set_xlabel("Hill coefficient n [-]")
    ax2.set_ylabel("input ratio for 10% -> 90% [-]")
    ax2.set_title("How much input change\nflips the output")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "m2_06_hill_curves.png", dpi=150)
    plt.close(fig)
    print(f"図を保存: {OUT_DIR / 'm2_06_hill_curves.png'}")


if __name__ == "__main__":
    main()
