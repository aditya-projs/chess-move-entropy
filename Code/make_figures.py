"""Generate publication figures (monochrome diagram + 10 coloured data graphs) for 02_Chess_Entropy."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data"
FIG_DIR = ROOT / "Results" / "figures"


def make_pipeline_diagram() -> None:
    """Monochrome pipeline diagram with uncoloured (white-fill, black-border) boxes."""
    fig, ax = plt.subplots(figsize=(10.5, 3.2))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    boxes = [
        (0.25, 1.0, 1.85, 1.2, "1. Multi-Month\nLichess Stream", "120 MB zstd total\n(6 months, <500 MB)"),
        (2.40, 1.0, 1.80, 1.2, "2. Filtering &\nClock Guard", "Rapid & Blitz only\nclk >= 30s, ply <= 80"),
        (4.50, 1.0, 1.85, 1.2, "3. Bias-Corrected\nEstimators", "Grassberger (primary)\nMLE, MM, Chao-Shen"),
        (6.65, 1.0, 1.65, 1.2, "4. N_min Gate\n& CIs", "N >= 50 kept\n< 50 excluded"),
        (8.60, 1.0, 1.65, 1.2, "5. Stress Tests\n& Stockfish", "Equal-N, Blitz/Rapid\nCloud Eval & [%eval]"),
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
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=8.7, fontweight="bold", color="black")
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=7.5, color="#222222")

    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2] + 0.05
        x2 = boxes[i + 1][0] - 0.05
        y = 1.6
        ax.annotate("", xy=(x2, y), xytext=(x1, y), arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))

    ax.text(5.25, 2.78, "Grade-11 Pipeline Overview: Bounded Information-Entropy Analysis of Human Chess Moves", ha="center", va="center", fontsize=10.6, fontweight="bold", color="black")
    ax.text(5.25, 0.35, "Note: Shannon entropy H (bits) is strictly distinct from thermodynamic entropy S = k_B ln(Omega) (J/K).", ha="center", va="center", fontsize=8.2, style="italic", color="#222222")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig0_pipeline_diagram.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_worked_example_figure() -> None:
    moves = ["1.e4", "1.d4", "1.Nf3", "1.c4", "Other (16)"]
    probs = np.array([0.45, 0.30, 0.10, 0.08, 0.07])
    h_terms = -probs * np.log2(probs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5))
    bars = ax1.bar(moves, probs, color="#2563eb", edgecolor="#1e3a8a")
    ax1.set_title("Worked Move Distribution (Ply 1, 5 Buckets)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Probability p_i", fontsize=9)
    ax1.set_ylim(0, 0.56)
    ax1.grid(axis="y", alpha=0.25)
    for b, p in zip(bars, probs):
        ax1.text(b.get_x() + b.get_width() / 2, p + 0.015, f"{p:.2f}", ha="center", fontsize=8.2)

    bars2 = ax2.bar(moves, h_terms, color="#0d9488", edgecolor="#115e59")
    total_h = float(np.sum(h_terms))
    ax2.set_title(f"Surprisal Terms -p_i log2(p_i)  [H_5 = {total_h:.3f} bits]", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Contribution [bits]", fontsize=9)
    ax2.set_ylim(0, 0.65)
    ax2.grid(axis="y", alpha=0.25)
    for b, val in zip(bars2, h_terms):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_worked_entropy_example.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_stage_d_e_figures() -> None:
    cat_path = DATA_DIR / "stage_d_category_entropy.csv"
    if not cat_path.exists():
        return
    df_cat = pd.read_csv(cat_path)
    if df_cat.empty:
        return

    order = ["<1200", "1200-1499", "1500-1799", "1800-2099", "2100+"]

    # Figure 3: Entropy vs ply_bin by rating bracket
    fig, ax = plt.subplots(figsize=(9.5, 4.1))
    for br in order:
        sub = df_cat[df_cat["rating_bracket"] == br]
        grouped = sub.groupby("ply_bin", as_index=False).apply(
            lambda g: pd.Series({"H_gb": np.average(g["H_grassberger"], weights=g["N"]), "N": g["N"].sum()}),
            include_groups=False,
        )
        ax.plot(grouped["ply_bin"], grouped["H_gb"], marker="o", markersize=4, linewidth=1.6, label=br)
    ax.set_title("Stage D: Bias-Corrected Category Entropy H_Grassberger vs. Ply Bin", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Ply Bin (start ply, up to 80)", fontsize=9.5)
    ax.set_ylabel("Entropy [bits]", fontsize=9.5)
    ax.grid(alpha=0.25)
    ax.legend(title="Rating Bracket", fontsize=8, title_fontsize=8.5, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_entropy_vs_ply.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Estimator sensitivity
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    means = [df_cat["H_mle"].mean(), df_cat["H_mm"].mean(), df_cat["H_grassberger"].mean(), df_cat["H_chao_shen"].mean()]
    labels = ["MLE", "Miller-Madow", "Grassberger", "Chao-Shen"]
    bars = ax.bar(labels, means, color=["#ef4444", "#f59e0b", "#2563eb", "#10b981"])
    ax.set_title("Stage E: Mean Category Entropy Across Estimators (N >= 50 cells)", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("Mean Entropy [bits]", fontsize=9.5)
    ax.set_ylim(3.0, 3.22)
    ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_estimator_sensitivity.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Cross-month consistency (5 primary + independent 2023-01)
    m_path = DATA_DIR / "stage_e_cross_month.csv"
    indep_path = DATA_DIR / "stage_e_independent_2023_01.csv"
    if m_path.exists():
        df_m = pd.read_csv(m_path)
        if indep_path.exists():
            df_i = pd.read_csv(indep_path)
            if not df_i.empty:
                row_i = pd.DataFrame([{
                    "month": "2023-01 (indep)",
                    "count": len(df_i),
                    "mean": df_i["H_grassberger"].mean(),
                    "std": df_i["H_grassberger"].std(),
                }])
                df_m = pd.concat([df_m[["month", "count", "mean", "std"]], row_i], ignore_index=True)
        if not df_m.empty:
            fig, ax = plt.subplots(figsize=(8.8, 3.6))
            ax.errorbar(df_m["month"], df_m["mean"], yerr=df_m["std"], fmt="o-", capsize=4, color="#1d4ed8")
            ax.set_title("Stage E: Cross-Month Consistency (5 Primary + Independent 2023-01)", fontsize=10.2, fontweight="bold")
            ax.set_xlabel("Sampled Lichess Month", fontsize=9.5)
            ax.set_ylabel("Mean +/- SD H_Grassberger [bits]", fontsize=9.5)
            ax.grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(FIG_DIR / "fig5_cross_month.png", dpi=220, bbox_inches="tight")
            plt.close(fig)

    # Figure 6: Stockfish Multi-PV gap & Embedded PGN Eval CPL
    reg_path = DATA_DIR / "stage_e_stockfish_regime_by_rating.csv"
    cpl_path = DATA_DIR / "stage_e_pgn_cpl_by_rating.csv"
    if reg_path.exists() and cpl_path.exists():
        df_reg = pd.read_csv(reg_path)
        df_cpl = pd.read_csv(cpl_path)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
        x = np.arange(len(order))
        w = 0.35
        flex = [df_reg[(df_reg["rating_bracket"] == b) & (df_reg["regime"].str.startswith("Flexible"))]["mean_H_norm"].values[0] for b in order]
        forc = [df_reg[(df_reg["rating_bracket"] == b) & (df_reg["regime"].str.startswith("Forced"))]["mean_H_norm"].values[0] for b in order]
        ax1.bar(x - w / 2, flex, w, label="Flexible (delta_12 < 30 cp)", color="#3b82f6")
        ax1.bar(x + w / 2, forc, w, label="Forced (delta_12 >= 30 cp)", color="#dc2626")
        ax1.set_xticks(x)
        ax1.set_xticklabels(order, fontsize=8.5)
        ax1.set_ylabel("Mean Normalized Entropy H_norm", fontsize=9)
        ax1.set_title("Stockfish Cloud Eval: Forced vs. Flexible FENs", fontsize=9.8, fontweight="bold")
        ax1.legend(fontsize=8)
        ax1.grid(axis="y", alpha=0.25)

        cpls = [df_cpl[df_cpl["rating_bracket"] == b]["mean_cpl"].values[0] for b in order]
        blund = [df_cpl[df_cpl["rating_bracket"] == b]["blunder_rate_ge_100cp"].values[0] * 100.0 for b in order]
        ax2.bar(x, cpls, color="#0d9488", alpha=0.85)
        ax2.set_xticks(x)
        ax2.set_xticklabels(order, fontsize=8.5)
        ax2.set_ylabel("Mean Centipawn Loss [cp]", fontsize=9, color="#0f766e")
        ax2.set_title("2023-01 PGN [%eval]: Mean CPL & Blunder Rate", fontsize=9.8, fontweight="bold")
        ax2.grid(axis="y", alpha=0.25)
        ax2_r = ax2.twinx()
        ax2_r.plot(x, blund, "o-", color="#b45309", linewidth=1.8)
        ax2_r.set_ylabel("Blunder Rate >= 100 cp [%]", fontsize=9, color="#b45309")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig6_stockfish_entropy.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

    # Figure 7: Equal-N subsampling rating gradient
    eq_path = DATA_DIR / "stage_e_equal_n_subsampling.csv"
    if eq_path.exists():
        df_eq = pd.read_csv(eq_path)
        df_eq["rating_bracket"] = pd.Categorical(df_eq["rating_bracket"], categories=order, ordered=True)
        df_eq = df_eq.sort_values("rating_bracket")
        fig, ax = plt.subplots(figsize=(8.6, 3.6))
        x = np.arange(len(df_eq))
        ax.errorbar(x, df_eq["H_grassberger_mean"], yerr=df_eq["H_grassberger_sd"], fmt="o-", capsize=5, linewidth=1.8, color="#2563eb", label="Grassberger (mean +/- SD)")
        ax.plot(x, df_eq["H_mle_mean"], "s--", color="#ef4444", linewidth=1.5, label="MLE (mean)")
        ax.set_xticks(x)
        ax.set_xticklabels(df_eq["rating_bracket"], fontsize=9)
        ax.set_ylabel("Early-Ply Entropy [bits]", fontsize=9.5)
        ax.set_title("Stage E: Equal-N (N = 500) Subsampling Rating Gradient", fontsize=10.2, fontweight="bold")
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig7_equal_n_rating_gradient.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

    # Figure 8: Blitz vs Rapid entropy across ply bins
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    for tc, col, mk in [("Blitz", "#1d4ed8", "o"), ("Rapid", "#059669", "s")]:
        sub = df_cat[df_cat["time_control"] == tc]
        g = sub.groupby("ply_bin", as_index=False).apply(
            lambda x: pd.Series({"H_gb": np.average(x["H_grassberger"], weights=x["N"])}),
            include_groups=False,
        )
        ax.plot(g["ply_bin"], g["H_gb"], marker=mk, markersize=4.5, linewidth=1.7, color=col, label=tc)
    ax.set_title("Stage E: Blitz vs. Rapid Category Entropy Trajectory (Plies 1-80)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Ply Bin (start ply)", fontsize=9.5)
    ax.set_ylabel("Weighted Mean H_Grassberger [bits]", fontsize=9.5)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_blitz_vs_rapid_by_ply.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 9: Exact-FEN attrition by ply & Ply-1 opening diversity by rating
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
        ply1["rating_bracket"] = pd.Categorical(ply1["rating_bracket"], categories=order, ordered=True)
        ply1 = ply1.sort_values("rating_bracket")
        bars = ax2.bar(ply1["rating_bracket"].astype(str), ply1["H_grassberger"], color="#f59e0b", edgecolor="#92400e")
        ax2.set_title("Ply-1 Opening Repertoire Entropy by Rating", fontsize=9.8, fontweight="bold")
        ax2.set_ylabel("H_Grassberger [bits]", fontsize=9)
        ax2.set_ylim(1.4, 2.05)
        ax2.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, ply1["H_grassberger"]):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8.2)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig9_fen_sparsity_and_ply1.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

    # Figure 10: Stockfish delta_12 scatter (<1200 vs 2100+) & 2023-01 PGN eval regime entropy
    sf_m_path = DATA_DIR / "stage_e_fen_stockfish_merged.csv"
    ev_r_path = DATA_DIR / "stage_e_pgn_eval_regimes.csv"
    if sf_m_path.exists() and ev_r_path.exists():
        df_sfm = pd.read_csv(sf_m_path).dropna(subset=["sf_delta_12"])
        df_evr = pd.read_csv(ev_r_path)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
        for br, col, lbl in [("<1200", "#ef4444", "<1200 (r = -0.172)"), ("2100+", "#2563eb", "2100+ (r = -0.386)")]:
            sub = df_sfm[df_sfm["rating_bracket"] == br]
            ax1.scatter(sub["sf_delta_12"], sub["H_norm_grassberger"], alpha=0.55, s=22, color=col, label=lbl)
            m_fit, b_fit = np.polyfit(sub["sf_delta_12"], sub["H_norm_grassberger"], 1)
            xs = np.linspace(0, sub["sf_delta_12"].max(), 50)
            ax1.plot(xs, m_fit * xs + b_fit, color=col, linewidth=1.8)
        ax1.set_title("Stockfish Gap delta_12 vs. Human H_norm", fontsize=9.8, fontweight="bold")
        ax1.set_xlabel("Stockfish Best-Move Gap delta_12 [cp]", fontsize=9)
        ax1.set_ylabel("Normalized Entropy H_norm", fontsize=9)
        ax1.legend(fontsize=8.2)
        ax1.grid(alpha=0.25)

        x = np.arange(len(order))
        w = 0.35
        eq_v = [df_evr[(df_evr["rating_bracket"] == b) & (df_evr["eval_regime"].str.startswith("Equal"))]["H_grassberger"].values[0] for b in order]
        imb_v = [df_evr[(df_evr["rating_bracket"] == b) & (df_evr["eval_regime"].str.startswith("Imbalanced"))]["H_grassberger"].values[0] for b in order]
        ax2.bar(x - w / 2, eq_v, w, label="Equal (|eval| <= 100 cp)", color="#14b8a6")
        ax2.bar(x + w / 2, imb_v, w, label="Imbalanced (|eval| > 100 cp)", color="#f97316")
        ax2.set_xticks(x)
        ax2.set_xticklabels(order, fontsize=8.5)
        ax2.set_ylabel("Category Entropy H_Grassberger [bits]", fontsize=9)
        ax2.set_ylim(2.5, 3.7)
        ax2.set_title("2023-01 PGN [%eval] Regimes by Rating", fontsize=9.8, fontweight="bold")
        ax2.legend(fontsize=8)
        ax2.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig10_stockfish_scatter_and_eval_regimes.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

    # Figure 11: 2D Heatmap of H_Grassberger across Rating Bracket x Ply Bin
    piv = df_cat.groupby(["rating_bracket", "ply_bin"], as_index=False).apply(
        lambda g: pd.Series({"H_gb": np.average(g["H_grassberger"], weights=g["N"])}),
        include_groups=False,
    ).pivot(index="rating_bracket", columns="ply_bin", values="H_gb").reindex(order)
    fig, ax = plt.subplots(figsize=(10.2, 3.4))
    im = ax.imshow(piv.values, aspect="auto", cmap="viridis")
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(order, fontsize=8.8)
    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_xticklabels(piv.columns, fontsize=8.2)
    ax.set_xlabel("Ply Bin (start ply)", fontsize=9.2)
    ax.set_ylabel("Rating Bracket", fontsize=9.2)
    ax.set_title("Stage D Overview: Weighted Move-Category Entropy H_Grassberger [bits]", fontsize=10.2, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("H_Grassberger [bits]", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_category_heatmap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_pipeline_diagram()
    make_worked_example_figure()
    make_stage_d_e_figures()
    print("Figures generated in", FIG_DIR)


if __name__ == "__main__":
    main()
