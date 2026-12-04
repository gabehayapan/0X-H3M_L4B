"""M6-07: H₂ の VQE（NumPy だけ）と厳密な対角化を比べる（学習目的）。

実行:  uv run python scripts/m6_07_vqe_h2.py
出力:  表（エネルギーと厳密解との差）、outputs/figures/m6_07_vqe_h2.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from chemcomp.constants import CHEMICAL_ACCURACY_HARTREE, HARTREE_KCAL_MOL
from chemcomp.vqe import (
    H2_BOND_LENGTH_ANGSTROM,
    H2_COEFFS_HARTREE,
    H2_FCI_REFERENCE_HARTREE,
    energy,
    energy_with_shots,
    exact_ground_energy,
    hamiltonian,
    nuclear_repulsion_hartree,
    run_vqe,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"
SEED = 42  # 測定のばらつき（乱数）の種。再現性のため固定
SHOT_COUNTS = [100, 1_000, 10_000, 100_000]  # 1つのパウリ項あたりの測定回数
N_REPEATS = 200  # 同じ shots で何回くり返してばらつきを見るか（20 回では標準偏差の見積もり自体がぶれる）


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    h = hamiltonian(H2_COEFFS_HARTREE)
    e_nuc = nuclear_repulsion_hartree(H2_BOND_LENGTH_ANGSTROM)
    e_exact = exact_ground_energy(h)
    e_hf = energy(0.0, h)  # θ = 0（ハートリー・フォック状態）
    theta_opt, e_vqe = run_vqe(h)
    rng = np.random.default_rng(SEED)

    print(f"H₂, 結合長 {H2_BOND_LENGTH_ANGSTROM} Å, STO-3G, 2量子ビット")
    print(f"核の反発エネルギー = {e_nuc:.6f} Ha（電子のエネルギーに足すと全エネルギー）")
    print(f"最適な θ = {theta_opt:.4f} rad\n")

    def row(name: str, e_elec: float, note: str = "", spread: float | None = None) -> None:
        """spread があるときは「1回の見積もりのばらつき」で化学的精度を判定する（平均ではなく）。"""
        diff = e_elec - e_exact
        err = abs(diff) if spread is None else spread
        ok = "OK" if err < CHEMICAL_ACCURACY_HARTREE else "NG"
        print(f"{name:<26} | {e_elec + e_nuc:>11.6f} | {diff * 1e3:>9.4f} | {diff * HARTREE_KCAL_MOL:>8.4f} | {ok:^5} | {note}")

    print(f"{'方法':<24} | {'全エネルギー':>9} | {'差 [mHa]':>9} | {'差[kcal/mol]':>8} | 化学的精度 | 備考")
    print(f"{'':<26} | {'[Ha]':>11} |")
    print("-" * 96)
    row("厳密な対角化", e_exact, "基準")
    row("ハートリー・フォック (θ=0)", e_hf, "電子相関なし")
    row("VQE（状態ベクトル）", e_vqe, "測定のばらつきなし")
    shot_stats = []
    for shots in SHOT_COUNTS:
        samples = [energy_with_shots(theta_opt, H2_COEFFS_HARTREE, shots, rng) for _ in range(N_REPEATS)]
        mean, std = float(np.mean(samples)), float(np.std(samples))
        shot_stats.append((shots, mean, std))
        row(f"VQE（{shots:,} shots）", mean, f"{N_REPEATS} 回の平均。1回のばらつき ±{std * 1e3:.2f} mHa", spread=std)
    print("-" * 96)
    print("shots の行の「化学的精度」は、平均ではなく1回の見積もりのばらつき（標準偏差）で判定")
    print(f"参考: 同じ基底の Full CI の目安 {H2_FCI_REFERENCE_HARTREE} Ha（要一次確認）")
    print(f"化学的精度 = {CHEMICAL_ACCURACY_HARTREE * 1e3:.1f} mHa（約 1 kcal/mol）\n")

    # 図: 左 E(θ) の地形、右 shots と誤差
    thetas = np.linspace(-np.pi, np.pi, 400)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(thetas, [energy(t, h) + e_nuc for t in thetas], color="black", label="E(θ) (VQE ansatz)")
    ax1.axhline(e_exact + e_nuc, color="red", ls="--", lw=0.8, label="exact ground state")
    ax1.plot([0.0], [e_hf + e_nuc], "o", color="gray", label="Hartree-Fock (θ = 0)")
    ax1.plot([theta_opt], [e_vqe + e_nuc], "o", color="red", label=f"VQE minimum (θ = {theta_opt:.3f})")
    ax1.set_xlabel("ansatz parameter θ [rad]")
    ax1.set_ylabel("total energy [Hartree]")
    ax1.set_title("Energy landscape of the 1-parameter ansatz")
    ax1.legend(fontsize=7)

    shots_arr = np.array([s for s, _, _ in shot_stats], dtype=float)
    stds = np.array([sd for _, _, sd in shot_stats])
    ax2.loglog(shots_arr, stds * 1e3, "o-", label="spread of VQE estimate")
    ax2.loglog(shots_arr, stds[0] * 1e3 * np.sqrt(shots_arr[0] / shots_arr), ":", color="gray", label="∝ 1/√shots")
    ax2.axhline(CHEMICAL_ACCURACY_HARTREE * 1e3, color="red", ls="--", lw=0.8, label="chemical accuracy (1.6 mHa)")
    ax2.set_xlabel("shots per Pauli term")
    ax2.set_ylabel("std of energy estimate [mHa]")
    ax2.set_title("Shot noise")
    ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "m6_07_vqe_h2.png", dpi=150)
    plt.close(fig)
    print(f"図を保存: {OUT_DIR / 'm6_07_vqe_h2.png'}")


if __name__ == "__main__":
    main()
