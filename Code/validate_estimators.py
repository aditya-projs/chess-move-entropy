"""Stage C: Synthetic validation of Shannon entropy estimators against known distributions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from entropy_estimators import (
    bootstrap_entropy_ci,
    entropy_chao_shen,
    entropy_grassberger,
    entropy_miller_madow,
    entropy_mle,
    exact_shannon_entropy,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data"
FIG_DIR = ROOT / "Results" / "figures"


def make_distributions() -> Dict[str, np.ndarray]:
    # 1. Uniform over K=30 legal moves
    p_unif = np.full(30, 1.0 / 30.0)

    # 2. Zipf / Power-law over K=35 moves (s = 1.15)
    ranks = np.arange(1, 36, dtype=np.float64)
    p_zipf = ranks ** (-1.15)
    p_zipf /= p_zipf.sum()

    # 3. Peaked / Forced-move distribution over K=30 moves
    p_tail = 0.6 ** np.arange(29, dtype=np.float64)
    p_tail = 0.15 * (p_tail / p_tail.sum())
    p_peaked = np.concatenate([[0.85], p_tail])

    return {
        "Uniform (K=30)": p_unif,
        "Zipf s=1.15 (K=35)": p_zipf,
        "Peaked / Forced (K=30)": p_peaked,
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(20261222)
    dists = make_distributions()
    sample_sizes = [10, 20, 30, 50, 100, 200, 500, 1000, 2500]
    n_trials = 400

    estimators = {
        "MLE (Plug-in)": entropy_mle,
        "Miller-Madow": entropy_miller_madow,
        "Grassberger": entropy_grassberger,
        "Chao-Shen": entropy_chao_shen,
    }

    rows: List[dict] = []
    for dist_name, probs in dists.items():
        h_true = exact_shannon_entropy(probs)
        for N in sample_sizes:
            draws = rng.multinomial(N, probs, size=n_trials)
            for est_name, est_fn in estimators.items():
                vals = np.fromiter((est_fn(row) for row in draws), dtype=np.float64, count=n_trials)
                err = vals - h_true
                rows.append(
                    {
                        "distribution": dist_name,
                        "K": len(probs),
                        "H_true": h_true,
                        "N": N,
                        "estimator": est_name,
                        "mean_est": float(np.mean(vals)),
                        "bias": float(np.mean(err)),
                        "abs_bias": float(np.abs(np.mean(err))),
                        "rmse": float(np.sqrt(np.mean(err**2))),
                        "sd": float(np.std(vals, ddof=1)),
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "stage_c_validation.csv", index=False)

    # Also test 95% bootstrap CI empirical coverage on Zipf at N=50 and N=100
    coverage_records = []
    p_zipf = dists["Zipf s=1.15 (K=35)"]
    h_zipf = exact_shannon_entropy(p_zipf)
    for N_cov in [50, 100, 200]:
        hits = 0
        widths = []
        n_cov_trials = 200
        draws = rng.multinomial(N_cov, p_zipf, size=n_cov_trials)
        for row in draws:
            _, lo, hi = bootstrap_entropy_ci(row, estimator="grassberger", n_boot=250, rng=rng)
            if lo <= h_zipf <= hi:
                hits += 1
            widths.append(hi - lo)
        coverage_records.append(
            {
                "N": N_cov,
                "H_true": h_zipf,
                "coverage_95": hits / n_cov_trials,
                "mean_ci_width_bits": float(np.mean(widths)),
            }
        )

    summary = {
        "n_trials_per_cell": n_trials,
        "true_entropies_bits": {k: exact_shannon_entropy(v) for k, v in dists.items()},
        "zipf_at_N50": df[(df["distribution"] == "Zipf s=1.15 (K=35)") & (df["N"] == 50)].to_dict(
            orient="records"
        ),
        "zipf_at_N100": df[(df["distribution"] == "Zipf s=1.15 (K=35)") & (df["N"] == 100)].to_dict(
            orient="records"
        ),
        "bootstrap_coverage_zipf_grassberger": coverage_records,
    }
    (DATA_DIR / "stage_c_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plot Figure 1: 2x3 grid (top: bias vs N; bottom: RMSE vs N)
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2), sharex=True)
    colors = {
        "MLE (Plug-in)": "#d62728",
        "Miller-Madow": "#ff7f0e",
        "Grassberger": "#1f77b4",
        "Chao-Shen": "#2ca02c",
    }
    markers = {
        "MLE (Plug-in)": "o",
        "Miller-Madow": "s",
        "Grassberger": "^",
        "Chao-Shen": "D",
    }

    for col, dist_name in enumerate(dists.keys()):
        sub = df[df["distribution"] == dist_name]
        ax_b = axes[0, col]
        ax_r = axes[1, col]
        h_true = sub["H_true"].iloc[0]

        for est_name in estimators.keys():
            esub = sub[sub["estimator"] == est_name]
            ax_b.plot(
                esub["N"],
                esub["bias"],
                marker=markers[est_name],
                color=colors[est_name],
                linewidth=1.5,
                markersize=4,
                label=est_name,
            )
            ax_r.plot(
                esub["N"],
                esub["rmse"],
                marker=markers[est_name],
                color=colors[est_name],
                linewidth=1.5,
                markersize=4,
                label=est_name,
            )

        ax_b.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax_b.axvline(50, color="gray", linestyle=":", linewidth=1.0)
        ax_r.axvline(50, color="gray", linestyle=":", linewidth=1.0, label="N_min = 50" if col == 0 else None)
        ax_b.set_title(f"{dist_name}\n(H_true = {h_true:.3f} bits)", fontsize=9.5)
        ax_b.set_xscale("log")
        ax_r.set_xscale("log")
        ax_r.set_xlabel("Sample Size N (log scale)", fontsize=8.5)
        ax_b.grid(alpha=0.25)
        ax_r.grid(alpha=0.25)

    axes[0, 0].set_ylabel("Bias: E[H_hat] - H_true [bits]", fontsize=8.5)
    axes[1, 0].set_ylabel("RMSE [bits]", fontsize=8.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, fontsize=8.5, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Stage C Validation: Finite-Sample Bias and RMSE on Known Synthetic Distributions", y=1.03, fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig1_stage_c_validation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Stage C validation complete. Saved CSV, JSON, and fig1_stage_c_validation.png")


if __name__ == "__main__":
    main()
