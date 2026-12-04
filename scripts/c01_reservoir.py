"""C-01: ランダムな反応ネットワークでリザバー計算を再現する。

⚠️ 反応ネットワークはランダムに作った架空のもの（実在の反応ではない）。

タスク（入力 u_k は 0〜1 の一様乱数、ステップごとに変わる）:
    記憶     : y_k = u_(k−1)           （1つ前の入力を覚えているか）
    非線形   : y_k = u_k × u_(k−1)     （今と1つ前の入力の掛け算ができるか）

比較:
    入力だけ    : 同じ線形の読み出しに「今の入力 u_k」だけを渡す → 過去も掛け算も見えないので解けないはず
    1次反応だけ : 同じネットワークから2次反応を除いたもの（線形な反応系）→ 記憶はできても、掛け算はできないはず

実行:  uv run python scripts/c01_reservoir.py
出力:  outputs/figures/c01_reservoir.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from chemcomp.reservoir import CSTR, fit_readout, nrmse, random_crn, run_reservoir

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"

SEED = 7  # 乱数シード（ネットワークと入力列の両方）[−]
N_SPECIES = 10  # 化学種の数 [−]
N_BIMOLECULAR = 12  # 2次反応の数 [−]（非線形性の源）

CSTR_SETTINGS = CSTR(
    dilution_per_s=0.1,  # 希釈率 D [1/s]（液が入れ替わる平均時間 10 s）
    feed_conc_m=1e-3,  # u = 1 のときの X0 の流入濃度 [M]（1 mM）
    step_s=10.0,  # 1ステップの長さ [s]（入れ替わり時間と同じ程度 = 1つ前の入力の影響が少し残る）
)

N_WASHOUT = 20  # 最初の捨てるステップ数（空の槽から始まる影響を除く）[−]
N_TRAIN = 300  # 学習に使うステップ数 [−]
N_TEST = 100  # 評価に使うステップ数 [−]
RIDGE = 1e-4  # リッジ回帰の罰則 λ [−]（標準化した特徴に対して）
N_PLOT = 40  # 図に描くテストのステップ数 [−]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    crn = random_crn(N_SPECIES, N_BIMOLECULAR, rng)
    print(crn)
    print()

    n_total = N_WASHOUT + N_TRAIN + N_TEST
    u = rng.uniform(0.0, 1.0, size=n_total)
    states = run_reservoir(crn, CSTR_SETTINGS, u)
    linear_crn = random_crn(N_SPECIES, 0, np.random.default_rng(SEED))  # 同じシード → 同じ1次反応、2次反応なし
    linear_states = run_reservoir(linear_crn, CSTR_SETTINGS, u)

    u_prev = np.concatenate([[0.0], u[:-1]])
    tasks = {"memory: y = u(k-1)": u_prev, "nonlinear: y = u(k)*u(k-1)": u * u_prev}
    train = slice(N_WASHOUT, N_WASHOUT + N_TRAIN)
    test = slice(N_WASHOUT + N_TRAIN, n_total)

    fig, axes = plt.subplots(len(tasks), 1, figsize=(8, 5.5), sharex=True)
    print(f"{'タスク (NRMSE)':<28} | {'リザバー':>8} | {'1次反応だけ':>10} | {'入力だけ':>8}")
    print("-" * 66)
    for ax, (name, y) in zip(axes, tasks.items()):
        reservoir = fit_readout(states[train], y[train], RIDGE)
        y_res = reservoir.predict(states[test])
        baseline = fit_readout(u[train, None], y[train], RIDGE)
        y_base = baseline.predict(u[test, None])
        linear = fit_readout(linear_states[train], y[train], RIDGE)
        y_lin = linear.predict(linear_states[test])
        e_res, e_lin, e_base = nrmse(y[test], y_res), nrmse(y[test], y_lin), nrmse(y[test], y_base)
        print(f"{name:<28} | {e_res:>8.3f} | {e_lin:>10.3f} | {e_base:>8.3f}")

        k = np.arange(N_PLOT)
        ax.plot(k, y[test][:N_PLOT], "o-", color="black", ms=3, lw=1, label="target")
        ax.plot(k, y_res[:N_PLOT], "s--", color="tab:blue", ms=3, lw=1,
                label=f"reservoir (NRMSE {e_res:.2f})")
        ax.plot(k, y_lin[:N_PLOT], "^-.", color="tab:orange", ms=3, lw=0.8,
                label=f"1st-order only (NRMSE {e_lin:.2f})")
        ax.plot(k, y_base[:N_PLOT], ":", color="tab:gray", lw=1,
                label=f"input only (NRMSE {e_base:.2f})")
        ax.set_title(name, fontsize=9)
        ax.set_ylabel("y [-]")
        ax.set_ylim(-0.3, 1.6)
        ax.legend(fontsize=7, loc="upper center", ncol=4)
    axes[-1].set_xlabel("test step k [-]")
    fig.suptitle(f"Chemical reservoir: random CRN ({N_SPECIES} species) in a CSTR", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "c01_reservoir.png", dpi=150)
    plt.close(fig)
    print("\nNRMSE: 0 = 完璧、1 = いつも平均値を答えるのと同じ")
    print(f"図を保存: {OUT_DIR / 'c01_reservoir.png'}")


if __name__ == "__main__":
    main()
