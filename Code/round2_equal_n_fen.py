"""Round 2 — Requirement 1:
Equal-N subsampling WITHOUT replacement (N=100 and N=50 sensitivity) per exact-FEN x rating cell
using saved Data/task4_fen_move_vectors.json (zero network downloads).
Redoes:
- Surviving position counts at N>=100 (and N>=50) across all 5 brackets
- H vs N curve per rating bracket (demonstrating finite-sample negative bias in raw/MLE vs Grassberger)
- Cluster-bootstrapped Spearman & Random-Intercept LMMs on equal-N subsampled H_norm, H_raw, and 2^H
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "Code") not in sys.path:
    sys.path.insert(0, str(ROOT / "Code"))

from entropy_estimators import entropy_grassberger, entropy_mle
from stage_e_rigorous_stats import bh_fdr, fit_random_intercept_lmm

DATA_DIR = ROOT / "Data"
ORDER = ["<1200", "1200-1499", "1500-1799", "1800-2099", "2100+"]


def subsample_counts_no_replace(cnt_dict: Dict[str, int], n_sub: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n_sub observations WITHOUT replacement from an exact count dictionary."""
    moves = list(cnt_dict.keys())
    counts = np.array([cnt_dict[m] for m in moves], dtype=np.int64)
    tot = int(counts.sum())
    if tot < n_sub:
        raise ValueError(f"Need >= {n_sub}, got {tot}")
    # Multivariate hypergeometric / expanded index sampling without replacement
    # Since tot <= ~250k, np.repeat + rng.choice or sequential hypergeometric is exact and fast.
    # Sequential hypergeometric over K <= 35 moves is O(K) regardless of N!
    rem = tot
    need = n_sub
    out = np.zeros(len(counts), dtype=np.int64)
    for i in range(len(counts) - 1):
        if need == 0:
            break
        ngood = int(counts[i])
        nbad = rem - ngood
        if ngood > 0:
            k_drawn = int(rng.hypergeometric(ngood, nbad, need))
        else:
            k_drawn = 0
        out[i] = k_drawn
        need -= k_drawn
        rem -= ngood
    out[-1] = need
    return out


def run_equal_n_fen_analysis() -> None:
    vec_map: Dict[str, Dict[str, int]] = json.loads((DATA_DIR / "task4_fen_move_vectors.json").read_text(encoding="utf-8"))
    df_fen = pd.read_csv(DATA_DIR / "stage_d_fen_entropy.csv")
    df_sf = pd.read_csv(DATA_DIR / "stage_e_stockfish_cloud_eval.csv")

    # Merge FEN table with Stockfish cloud evals
    df_m = df_fen.merge(df_sf, on="fen4", how="inner").dropna(subset=["sf_delta_12"]).copy()
    # Restrict to FENs present in all 5 brackets in df_m
    fen_counts_5 = df_m.groupby("fen4")["rating_bracket"].nunique()
    all5_fens = sorted(fen_counts_5[fen_counts_5 == 5].index.tolist())

    rng = np.random.default_rng(20261224)
    results_summary = {}

    for target_n, label in [(100, "N100"), (50, "N50")]:
        # Find FENs with N >= target_n in ALL 5 rating brackets
        surv_fens = []
        for f in all5_fens:
            sub = df_m[df_m["fen4"] == f]
            if (sub["N"] >= target_n).all() and all(f"{f}||{b}" in vec_map for b in ORDER):
                surv_fens.append(f)

        rows = []
        n_reps = 30  # Average over 30 independent without-replacement subsamples per cell to remove subsample noise
        for f in surv_fens:
            sub = df_m[df_m["fen4"] == f].set_index("rating_bracket")
            for b in ORDER:
                r = sub.loc[b]
                cnt_dict = vec_map[f"{f}||{b}"]
                h_gb_list, h_mle_list = [], []
                for _ in range(n_reps):
                    draw = subsample_counts_no_replace(cnt_dict, target_n, rng)
                    h_gb_list.append(entropy_grassberger(draw))
                    h_mle_list.append(entropy_mle(draw))
                h_gb = float(np.mean(h_gb_list))
                h_mle = float(np.mean(h_mle_list))
                h_max = float(r["H_max"])
                rows.append({
                    "fen4": f,
                    "rating_bracket": b,
                    "ply": int(r["ply"]),
                    "N_orig": int(r["N"]),
                    "N_sub": target_n,
                    "K_legal": int(r["K_legal"]),
                    "H_max": h_max,
                    "H_gb_sub": h_gb,
                    "H_mle_sub": h_mle,
                    "H_norm_sub": h_gb / h_max,
                    "perplexity_sub": 2.0 ** h_gb,
                    "sf_delta_12": float(r["sf_delta_12"]),
                })
        df_sub = pd.DataFrame(rows)
        df_sub.to_csv(DATA_DIR / f"round2_fen_equal_{label}.csv", index=False)

        # Check rating trend on equal-N surviving positions
        r_map = {b: i - 2.0 for i, b in enumerate(ORDER)}
        df_sub["r_num"] = df_sub["rating_bracket"].map(r_map)
        df_sub["gap10"] = df_sub["sf_delta_12"] / 10.0
        df_sub["gap_x_r"] = df_sub["gap10"] * df_sub["r_num"]
        df_sub["log2_k"] = np.log2(df_sub["K_legal"])

        br_means = df_sub.groupby("rating_bracket")[["H_gb_sub", "H_mle_sub", "H_norm_sub"]].mean().reindex(ORDER)

        # LMM on equal-N subsampled H_norm
        lmm_out = {}
        for mname, ycol, xcols in [
            ("H_norm", "H_norm_sub", ["gap10", "r_num", "gap_x_r"]),
            ("H_raw_log2K", "H_gb_sub", ["gap10", "r_num", "gap_x_r", "log2_k"]),
            ("Perplexity_log2K", "perplexity_sub", ["gap10", "r_num", "gap_x_r", "log2_k"]),
        ]:
            X = np.column_stack([np.ones(len(df_sub))] + [df_sub[c].to_numpy(dtype=np.float64) for c in xcols])
            y = df_sub[ycol].to_numpy(dtype=np.float64)
            res = fit_random_intercept_lmm(y, X, df_sub["fen4"].to_numpy())
            cnames = ["intercept"] + xcols
            lmm_out[mname] = {
                cn: {
                    "beta": float(res["beta"][j]),
                    "se": float(res["se"][j]),
                    "p": float(res["p"][j]),
                }
                for j, cn in enumerate(cnames)
            }
            lmm_out[mname]["icc"] = float(res["icc"])

        # Cluster-bootstrapped Spearman on equal-N
        sp_all = []
        f_arr = df_sub["fen4"].unique()
        for _ in range(500):
            picks = rng.choice(f_arr, size=len(f_arr), replace=True)
            s_df = pd.concat([df_sub[df_sub["fen4"] == ff] for ff in picks], ignore_index=True)
            sp_all.append(float(stats.spearmanr(s_df["sf_delta_12"], s_df["H_norm_sub"]).statistic))
        sp_pt = float(stats.spearmanr(df_sub["sf_delta_12"], df_sub["H_norm_sub"]).statistic)

        sp_by_br = {}
        for b in ORDER:
            sb = df_sub[df_sub["rating_bracket"] == b]
            sp_by_br[b] = float(stats.spearmanr(sb["sf_delta_12"], sb["H_norm_sub"]).statistic)

        results_summary[label] = {
            "target_N": target_n,
            "n_fens_surviving_all5": len(surv_fens),
            "n_rows": len(df_sub),
            "mean_by_bracket": br_means.to_dict(orient="index"),
            "spearman_overall": {
                "r": sp_pt,
                "ci_lo": float(np.quantile(sp_all, 0.025)),
                "ci_hi": float(np.quantile(sp_all, 0.975)),
            },
            "spearman_by_bracket": sp_by_br,
            "lmm": lmm_out,
        }

    # Also compute H vs N curve per rating bracket on the surviving N>=1000 FENs (or N>=500) to demonstrate N-dependence bias
    high_n_fens = []
    for f in all5_fens:
        sub = df_m[df_m["fen4"] == f]
        if (sub["N"] >= 500).all() and all(f"{f}||{b}" in vec_map for b in ORDER):
            high_n_fens.append(f)

    h_vs_n_rows = []
    for n_step in [20, 30, 50, 100, 200, 350, 500]:
        for b in ORDER:
            gb_vals, mle_vals = [], []
            for f in high_n_fens:
                cnt_dict = vec_map[f"{f}||{b}"]
                draw = subsample_counts_no_replace(cnt_dict, n_step, rng)
                gb_vals.append(entropy_grassberger(draw))
                mle_vals.append(entropy_mle(draw))
            h_vs_n_rows.append({
                "n_fens_pool": len(high_n_fens),
                "N_sub": n_step,
                "rating_bracket": b,
                "H_grassberger_mean": float(np.mean(gb_vals)),
                "H_mle_mean": float(np.mean(mle_vals)),
                "mle_minus_gb": float(np.mean(mle_vals) - np.mean(gb_vals)),
            })
    pd.DataFrame(h_vs_n_rows).to_csv(DATA_DIR / "round2_fen_h_vs_n.csv", index=False)

    (DATA_DIR / "round2_req1_summary.json").write_text(json.dumps(results_summary, indent=2), encoding="utf-8")
    print(json.dumps(results_summary, indent=2))
    print("High-N FEN pool count (N>=500 in all 5 brackets):", len(high_n_fens))


if __name__ == "__main__":
    run_equal_n_fen_analysis()
