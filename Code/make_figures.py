"""Generate publication figures (monochrome diagram + coloured 200-dpi data graphs) for 02_Chess_Entropy."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data"
FIG_DIR = ROOT / "Results" / "figures"
ORDER = ["<1200", "1200-1499", "1500-1799", "1800-2099", "2100+"]


def make_pipeline_diagram() -> None:
    """Monochrome pipeline diagram with uncoloured (white-fill, black-border) boxes."""
    fig, ax = plt.subplots(figsize=(10.5, 3.2))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    boxes = [
        (0.25, 1.0, 1.85, 1.2, "1. Multi-Month\nLichess Stream", "Bounded zstd stream\n(7 months, <500 MB)"),
        (2.40, 1.0, 1.80, 1.2, "2. Filtering &\nClock Guard", "Rapid & Blitz only\nclk >= 30s, ply <= 80"),
        (4.50, 1.0, 1.85, 1.2, "3. Bias-Corrected\nEstimators", "Grassberger (primary)\nJackknife & GT CIs"),
        (6.65, 1.0, 1.65, 1.2, "4. Equal-N & Pos.\nControls", "Subsample N=100\nWithin-descriptor"),
        (8.60, 1.0, 1.65, 1.2, "5. Mixed Models\n& Stockfish", "Split-sample & LMM\nCloud Eval & [%eval]"),
    ]
    for x, y, w, h, title, sub in boxes:
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.05,rounding_size=0.08",
            facecolor="white",
            edgecolor="black",
            linewidth=1.4,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color="black")
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=7.4, color="#222222")

    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2] + 0.05
        x2 = boxes[i + 1][0] - 0.05
        y = 1.6
        ax.annotate("", xy=(x2, y), xytext=(x1, y), arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))

    ax.text(5.25, 2.78, "Pipeline Overview: Move-Type Diversity, Descriptor Decomposition, and Engine Clarity", ha="center", va="center", fontsize=10.2, fontweight="bold", color="black")
    ax.text(5.25, 0.35, "Note: Shannon entropy H (bits) is strictly distinct from thermodynamic entropy $S = k_B \\ln(\\Omega)$ (J/K).", ha="center", va="center", fontsize=8.2, style="italic", color="#222222")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig0_pipeline_diagram.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_worked_example_figure() -> None:
    moves = ["1.e4", "1.d4", "1.Nf3", "1.c4", "Other (16)"]
    probs = np.array([0.45, 0.30, 0.10, 0.08, 0.07])
    h_terms = -probs * np.log2(probs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5))
    bars = ax1.bar(moves, probs, color="#2563eb", edgecolor="#1e3a8a")
    ax1.set_title("Worked Move Distribution (Ply 1, 5 Buckets)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Probability $p_i$", fontsize=9)
    ax1.set_ylim(0, 0.56)
    ax1.grid(axis="y", alpha=0.25)
    for b, p in zip(bars, probs):
        ax1.text(b.get_x() + b.get_width() / 2, p + 0.015, f"{p:.2f}", ha="center", fontsize=8.2)

    bars2 = ax2.bar(moves, h_terms, color="#0d9488", edgecolor="#115e59")
    total_h = float(np.sum(h_terms))
    ax2.set_title(f"Surprisal Terms $-p_i \\log_2(p_i)$  [$H_5 = {total_h:.3f}$ bits]", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Contribution [bits]", fontsize=9)
    ax2.set_ylim(0, 0.65)
    ax2.grid(axis="y", alpha=0.25)
    for b, val in zip(bars2, h_terms):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_worked_entropy_example.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_stage_d_e_figures() -> None:
    cat_path = DATA_DIR / "stage_d_category_entropy.csv"
    if not cat_path.exists():
        return
    df_cat = pd.read_csv(cat_path)
    if df_cat.empty:
        return

    # Figure 3: Move-type diversity vs ply_bin by rating bracket
    fig, ax = plt.subplots(figsize=(9.5, 4.1))
    for br in ORDER:
        sub = df_cat[df_cat["rating_bracket"] == br]
        grouped = sub.groupby("ply_bin", as_index=False).apply(
            lambda g: pd.Series({"H_gb": np.average(g["H_grassberger"], weights=g["N"]), "N": g["N"].sum()}),
            include_groups=False,
        )
        ax.plot(grouped["ply_bin"], grouped["H_gb"], marker="o", markersize=4, linewidth=1.6, label=br)
    ax.axvline(51, color="black", linestyle="--", linewidth=1.0, label="Sign reversal (~ply 51)")
    ax.set_title("Move-Type Diversity H$_{\\mathrm{Grassberger}}$(C | ply_bin, rating) Across Plies 1-80", fontsize=10.3, fontweight="bold")
    ax.set_xlabel("Ply Bin (start ply, up to 80)", fontsize=9.5)
    ax.set_ylabel("Move-Type Diversity [bits]", fontsize=9.5)
    ax.grid(alpha=0.25)
    ax.legend(title="Rating Bracket", fontsize=8, title_fontsize=8.5, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_entropy_vs_ply.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 4 (Req 6): Paired estimator differences with 95% bootstrap CIs across 160 cells
    pdiff_path = DATA_DIR / "round2_req6_paired_est_diffs.csv"
    if pdiff_path.exists():
        df_pd = pd.read_csv(pdiff_path)
        fig, ax = plt.subplots(figsize=(8.6, 3.2))
        y_pos = np.arange(len(df_pd))
        cols = ["#2563eb", "#f59e0b", "#10b981"]
        for i, row in df_pd.iterrows():
            m = row["mean_diff"]
            err_l = m - row["ci_lo"]
            err_h = row["ci_hi"] - m
            ax.errorbar(m, i, xerr=[[err_l], [err_h]], fmt="o", markersize=7, capsize=5, linewidth=1.8, color=cols[i % len(cols)])
            ax.text(m, i + 0.22, f"{m:+.5f} [{row['ci_lo']:+.5f}, {row['ci_hi']:+.5f}]", ha="center", fontsize=8.1)
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_pd["comparison"], fontsize=9.0)
        ax.set_ylim(-0.6, len(df_pd) - 0.3)
        ax.set_xlabel("Paired Difference Across 160 Empirical Cells (Mean & 95% CI) [bits]", fontsize=9.0)
        ax.set_title("Paired Estimator Differences (Move-Type Diversity, N >= 50)", fontsize=10.0, fontweight="bold", pad=10)
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig4_estimator_sensitivity.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Figure 5 (Req 6): Month-level cluster-bootstrap 95% CIs across all 8 slices (including 2023-05 non-holiday)
    mci_path = DATA_DIR / "round2_req6_month_ci.csv"
    if mci_path.exists():
        df_mc = pd.read_csv(mci_path)
        fig, ax = plt.subplots(figsize=(9.2, 3.8))
        x = np.arange(len(df_mc))
        yerr_l = df_mc["mean_H"] - df_mc["boot_ci_lo"]
        yerr_h = df_mc["boot_ci_hi"] - df_mc["mean_H"]
        ax.errorbar(x, df_mc["mean_H"], yerr=[yerr_l, yerr_h], fmt="o-", capsize=5, linewidth=1.7, color="#1d4ed8")
        ax.set_xticks(x)
        ax.set_xticklabels(df_mc["month"], fontsize=8.0, rotation=18, ha="right")
        ax.set_ylabel("Mean Move-Type Diversity [bits]", fontsize=9.2)
        ax.set_title("Cross-Month Stability with Cluster-Bootstrap 95% CIs (2016-2026 + 2023-05)", fontsize=10.0, fontweight="bold", pad=10)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig5_cross_month.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Figure 6 (Req 1): Equal-N (N=100) Clear-Edge vs Near-Equal & H vs N bias curve
    eq100_path = DATA_DIR / "round2_fen_equal_N100.csv"
    hvn_path = DATA_DIR / "round2_fen_h_vs_n.csv"
    if eq100_path.exists() and hvn_path.exists():
        df_100 = pd.read_csv(eq100_path)
        df_hvn = pd.read_csv(hvn_path)
        df_100["regime"] = np.where(df_100["sf_delta_12"] >= 30.0, "Clear-edge (>=30 cp)", "Near-equal (<30 cp)")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.9))
        x = np.arange(len(ORDER))
        w = 0.35
        near_vals = [df_100[(df_100["rating_bracket"] == b) & (df_100["regime"].str.startswith("Near"))]["H_norm_sub"].mean() for b in ORDER]
        clr_vals = [df_100[(df_100["rating_bracket"] == b) & (df_100["regime"].str.startswith("Clear"))]["H_norm_sub"].mean() for b in ORDER]
        ax1.bar(x - w / 2, near_vals, w, label="Near-equal (<30 cp)", color="#3b82f6")
        ax1.bar(x + w / 2, clr_vals, w, label="Clear-edge (>=30 cp)", color="#dc2626")
        ax1.set_xticks(x)
        ax1.set_xticklabels(ORDER, fontsize=8.3)
        ax1.set_ylabel("Mean H$_{\\mathrm{norm}}$ (Equal N=100)", fontsize=9)
        ax1.set_title("Equal-N (N=100, 79 FENs): Clear-Edge vs Near-Equal", fontsize=9.4, fontweight="bold")
        ax1.legend(fontsize=7.8)
        ax1.grid(axis="y", alpha=0.25)

        palette = ["#e11d48", "#f59e0b", "#10b981", "#2563eb", "#7c3aed"]
        for b, col in zip(ORDER, palette):
            sub_h = df_hvn[df_hvn["rating_bracket"] == b]
            ax2.plot(sub_h["N_sub"], sub_h["H_grassberger_mean"], "o-", color=col, markersize=3.8, linewidth=1.6, label=b)
            ax2.plot(sub_h["N_sub"], sub_h["H_mle_mean"], "--", color=col, alpha=0.65, linewidth=1.2)
        ax2.set_title("N-Dependence Bias on 16 High-N FENs (Solid: GB, Dashed: MLE)", fontsize=9.1, fontweight="bold")
        ax2.set_xlabel("Subsample Size N (without replacement)", fontsize=9)
        ax2.set_ylabel("Mean Entropy [bits]", fontsize=9)
        ax2.legend(fontsize=7.3, ncol=2)
        ax2.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig6_stockfish_entropy.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Figure 7 (Task 3c): Game-level cluster bootstrap for Early (1-25) & Late (51-80) plies
    boot_path = DATA_DIR / "task3_game_cluster_bootstrap.csv"
    if boot_path.exists():
        df_b = pd.read_csv(boot_path)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6))
        for ax, ph, col in [(ax1, "Early (1-25)", "#2563eb"), (ax2, "Late (51-80)", "#dc2626")]:
            sub = df_b[df_b["phase"] == ph].copy()
            sub["rating_bracket"] = pd.Categorical(sub["rating_bracket"], categories=ORDER, ordered=True)
            sub = sub.sort_values("rating_bracket")
            x = np.arange(len(sub))
            yerr_lo = sub["H_grassberger"] - sub["cluster_ci_lo"]
            yerr_hi = sub["cluster_ci_hi"] - sub["H_grassberger"]
            ax.errorbar(x, sub["H_grassberger"], yerr=[yerr_lo, yerr_hi], fmt="o-", capsize=5, linewidth=1.8, color=col)
            ax.set_xticks(x)
            ax.set_xticklabels(sub["rating_bracket"], fontsize=8.5)
            ax.set_ylabel("Move-Type Diversity [bits]", fontsize=9)
            ax.set_title(f"{ph}: Game-Cluster Bootstrap 95% CI", fontsize=9.6, fontweight="bold")
            ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig7_equal_n_rating_gradient.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Figure 8: Blitz vs Rapid move-type diversity across ply bins
    fig, ax = plt.subplots(figsize=(9.0, 3.7))
    for tc, col, mk in [("Blitz", "#1d4ed8", "o"), ("Rapid", "#059669", "s")]:
        sub = df_cat[df_cat["time_control"] == tc]
        g = sub.groupby("ply_bin", as_index=False).apply(
            lambda x: pd.Series({"H_gb": np.average(x["H_grassberger"], weights=x["N"])}),
            include_groups=False,
        )
        ax.plot(g["ply_bin"], g["H_gb"], marker=mk, markersize=4.5, linewidth=1.7, color=col, label=tc)
    ax.set_title("Blitz vs. Rapid Move-Type Diversity Trajectory (Plies 1-80)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Ply Bin (start ply)", fontsize=9.5)
    ax.set_ylabel("Weighted Mean H$_{\\mathrm{Grassberger}}$ [bits]", fontsize=9.5)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_blitz_vs_rapid_by_ply.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 9 (Req 4): Exact-FEN attrition by ply & Ply-1 U-shaped opening entropy by rating
    fen_path = DATA_DIR / "stage_d_fen_entropy.csv"
    if fen_path.exists():
        df_fen = pd.read_csv(fen_path)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.7))
        ply_counts = df_fen.groupby("ply")["fen4"].nunique()
        ax1.bar(ply_counts.index, ply_counts.values, color="#6366f1", edgecolor="#312e81")
        ax1.set_title("Surviving Exact-FENs (N >= 50) vs. Ply", fontsize=9.8, fontweight="bold")
        ax1.set_xlabel("Ply Number", fontsize=9)
        ax1.set_ylabel("Unique FENs Kept", fontsize=9)
        ax1.grid(axis="y", alpha=0.25)

        ply1 = df_fen[df_fen["ply"] == 1].copy()
        ply1["rating_bracket"] = pd.Categorical(ply1["rating_bracket"], categories=ORDER, ordered=True)
        ply1 = ply1.sort_values("rating_bracket")
        bars = ax2.bar(ply1["rating_bracket"].astype(str), ply1["H_grassberger"], color="#f59e0b", edgecolor="#92400e")
        ax2.set_title("Ply-1 Move-Level Entropy (U-Shaped Across Rating)", fontsize=9.5, fontweight="bold")
        ax2.set_ylabel("H$_{\\mathrm{Grassberger}}$ [bits]", fontsize=9)
        ax2.set_ylim(0.0, 2.2)
        ax2.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, ply1["H_grassberger"]):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", fontsize=8.2)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig9_fen_sparsity_and_ply1.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Figure 10 (Req 1 & Req 5): Equal-N (N=100) Stockfish delta_12 scatter & 2023-01 pre-move raw vs reweighted
    eq100_path = DATA_DIR / "round2_fen_equal_N100.csv"
    rew_path = DATA_DIR / "round2_req5_pre_post_reweighted.csv"
    if eq100_path.exists() and rew_path.exists():
        df_100 = pd.read_csv(eq100_path)
        df_rew = pd.read_csv(rew_path)
        df_rew_pre = df_rew[df_rew["eval_mode"] == "pre_move"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.8))
        for br, col in [("<1200", "#ef4444"), ("2100+", "#2563eb")]:
            sub = df_100[df_100["rating_bracket"] == br]
            ax1.scatter(sub["sf_delta_12"], sub["H_norm_sub"], alpha=0.6, s=24, color=col, label=br)
            m_fit, b_fit = np.polyfit(sub["sf_delta_12"], sub["H_norm_sub"], 1)
            xs = np.linspace(0, sub["sf_delta_12"].max(), 50)
            ax1.plot(xs, m_fit * xs + b_fit, color=col, linewidth=1.8)
        ax1.set_title("Equal-N (N=100): Stockfish Gap vs. H$_{\\mathrm{norm}}$", fontsize=9.6, fontweight="bold")
        ax1.set_xlabel("Stockfish Best-Move Gap $\\Delta_{12}$ [cp]", fontsize=9)
        ax1.set_ylabel("Normalized Entropy H$_{\\mathrm{norm}}$ (N=100)", fontsize=9)
        ax1.legend(fontsize=8.2)
        ax1.grid(alpha=0.25)

        x = np.arange(len(ORDER))
        for reg, col, mk, ls, lbl in [
            ("Equal (|eval|<=100cp)", "#0d9488", "o", "--", "Equal (raw pooled)"),
            ("Equal (|eval|<=100cp)", "#0f766e", "o", "-", "Equal (ply-reweighted)"),
            ("Imbalanced (|eval|>100cp)", "#f97316", "s", "--", "Imbalanced (raw pooled)"),
            ("Imbalanced (|eval|>100cp)", "#c2410c", "s", "-", "Imbalanced (ply-reweighted)"),
        ]:
            sub_r = df_rew_pre[df_rew_pre["eval_regime"] == reg].copy()
            sub_r["rating_bracket"] = pd.Categorical(sub_r["rating_bracket"], categories=ORDER, ordered=True)
            sub_r = sub_r.sort_values("rating_bracket")
            col_name = "raw_ply_weighted_H" if "raw" in lbl else "common_ply_reweighted_H"
            ax2.plot(x, sub_r[col_name], marker=mk, linestyle=ls, color=col, linewidth=1.6, label=lbl)
        ax2.set_xticks(x)
        ax2.set_xticklabels(ORDER, fontsize=8.3)
        ax2.set_ylabel("Move-Type Diversity [bits]", fontsize=9)
        ax2.set_title("2023-01 Pre-Move [%eval]: Raw vs. Ply-Reweighted", fontsize=9.5, fontweight="bold")
        ax2.legend(fontsize=7.3)
        ax2.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig10_stockfish_scatter_and_eval_regimes.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Figure 11 (Req 4): Within-Descriptor Decomposition & Rating Slope vs. Ply Bin
    dec_path = DATA_DIR / "round2_req4_equal_n_within_descriptor.csv"
    slp_path = DATA_DIR / "task2_ply_rating_slopes.csv"
    if dec_path.exists() and slp_path.exists():
        df_dec = pd.read_csv(dec_path)
        df_slp = pd.read_csv(slp_path)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.8))
        g_dec = df_dec.groupby("ply_bin", as_index=False)[["H_pooled_eq", "H_within_descriptor_eq", "H_between_descriptor_eq"]].mean()
        ax1.plot(g_dec["ply_bin"], g_dec["H_pooled_eq"], "o-", color="#111827", label="Pooled H(C | ply)")
        ax1.plot(g_dec["ply_bin"], g_dec["H_within_descriptor_eq"], "s-", color="#2563eb", label="Within-Descriptor H(C | D, ply)")
        ax1.plot(g_dec["ply_bin"], g_dec["H_between_descriptor_eq"], "^--", color="#dc2626", label="Between-Descriptor I(C; D | ply)")
        ax1.set_title("Equal-N Decomposition: Within- vs. Between-Descriptor", fontsize=9.2, fontweight="bold")
        ax1.set_xlabel("Ply Bin", fontsize=9)
        ax1.set_ylabel("Entropy / Mutual Info [bits]", fontsize=9)
        ax1.legend(fontsize=7.4)
        ax1.grid(alpha=0.25)

        yerr_l = df_slp["slope_per_bracket"] - df_slp["ci_lo"]
        yerr_h = df_slp["ci_hi"] - df_slp["slope_per_bracket"]
        ax2.errorbar(df_slp["ply_bin"], df_slp["slope_per_bracket"], yerr=[yerr_l, yerr_h], fmt="o-", capsize=3, color="#7c3aed")
        ax2.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax2.axvline(51, color="gray", linestyle=":", linewidth=1.0)
        ax2.set_title("Rating Slope vs. Ply Bin (95% CI, Reversal at Ply 51)", fontsize=9.3, fontweight="bold")
        ax2.set_xlabel("Ply Bin", fontsize=9)
        ax2.set_ylabel("Slope [bits / rating bracket]", fontsize=9)
        ax2.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig11_category_heatmap.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_pipeline_diagram()
    make_worked_example_figure()
    make_stage_d_e_figures()
    print("Round 2 figures generated at 200 dpi in", FIG_DIR)


if __name__ == "__main__":
    main()
