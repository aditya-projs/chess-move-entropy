"""Split-sample opening-popularity controls and paired estimator differences.

1. Split-sample opening-popularity control:
   - Random 50/50 splits without replacement from task4_fen_move_vectors.json:
     popularity (human_top1_share, sf_is_human_top1) is measured on Set A, while
     entropy (H_norm, H_raw, perplexity) is measured on Set B at equal N_B=50 or
     N_B=100 where available; a random-intercept LMM is fit per split and pooled.
   - Leave-one-month-out popularity (using round2_req2_fen_month_moves.json):
     for each held-out month, popularity is estimated from the other five months
     and entropy from the held-out month.
2. Paired estimator differences (Grassberger - MLE, Miller-Madow - MLE,
   Chao-Shen - Grassberger) across the 160 empirical cells with bootstrap 95% CIs.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "Code") not in sys.path:
    sys.path.insert(0, str(ROOT / "Code"))

from entropy_estimators import entropy_grassberger, entropy_mle
from round2_equal_n_fen import subsample_counts_no_replace
from stage_e_rigorous_stats import bh_fdr, fit_random_intercept_lmm

DATA_DIR = ROOT / "Data"
ORDER = ["<1200", "1200-1499", "1500-1799", "1800-2099", "2100+"]


def run_split_sample_lmm() -> dict:
    vec_map: Dict[str, Dict[str, int]] = json.loads((DATA_DIR / "task4_fen_move_vectors.json").read_text(encoding="utf-8"))
    df_fen = pd.read_csv(DATA_DIR / "stage_d_fen_entropy.csv")
    df_sf = pd.read_csv(DATA_DIR / "stage_e_stockfish_cloud_eval.csv")
    df_m = df_fen.merge(df_sf, on="fen4", how="inner").dropna(subset=["sf_delta_12"]).copy()

    # Keep FENs with N >= 100 in all 5 brackets (79 FENs -> at least 50 moves in Set A & 50 moves in Set B!)
    fens_5 = df_m.groupby("fen4")["rating_bracket"].nunique()
    all5 = sorted(fens_5[fens_5 == 5].index.tolist())
    surv_fens = [f for f in all5 if (df_m[df_m["fen4"] == f]["N"] >= 100).all() and all(f"{f}||{b}" in vec_map for b in ORDER)]

    rng = np.random.default_rng(20261224)
    r_map = {b: i - 2.0 for i, b in enumerate(ORDER)}

    n_splits = 40
    split_betas = []
    split_pvals = []
    for sp in range(n_splits):
        rows = []
        for f in surv_fens:
            sub = df_m[df_m["fen4"] == f].set_index("rating_bracket")
            for b in ORDER:
                r = sub.loc[b]
                cnt_dict = vec_map[f"{f}||{b}"]
                moves = list(cnt_dict.keys())
                tot = sum(cnt_dict.values())
                # Split without replacement: draw N_A = tot // 2 into Set A, remaining into Set B
                # Subsample Set A = 50 (or tot//2) and Set B = 50 without replacement!
                # Exact hypergeometric split: draw tot//2 into A, rest in B; then subsample B to N_B=50
                draw_A = subsample_counts_no_replace(cnt_dict, tot // 2, rng)
                cnt_A = {m: int(c) for m, c in zip(moves, draw_A) if c > 0}
                cnt_B_full = {m: int(cnt_dict[m] - c) for m, c in zip(moves, draw_A) if cnt_dict[m] - c > 0}
                draw_B = subsample_counts_no_replace(cnt_B_full, 50, rng)

                top_move_A, top_cnt_A = max(cnt_A.items(), key=lambda kv: kv[1])
                top1_share_A = top_cnt_A / sum(cnt_A.values())
                sf_match_A = 1.0 if top_move_A == r["sf_best_move"] else 0.0

                h_gb_B = entropy_grassberger(draw_B)
                h_norm_B = h_gb_B / float(r["H_max"])
                rows.append({
                    "fen4": f,
                    "r_num": r_map[b],
                    "gap10": float(r["sf_delta_12"]) / 10.0,
                    "H_norm_B": h_norm_B,
                    "top1_share_A": top1_share_A,
                    "sf_match_A": sf_match_A,
                })
        df_sp = pd.DataFrame(rows)
        df_sp["gap_x_r"] = df_sp["gap10"] * df_sp["r_num"]
        xcols = ["gap10", "r_num", "gap_x_r", "top1_share_A", "sf_match_A"]
        X = np.column_stack([np.ones(len(df_sp))] + [df_sp[c].to_numpy(dtype=np.float64) for c in xcols])
        y = df_sp["H_norm_B"].to_numpy(dtype=np.float64)
        res = fit_random_intercept_lmm(y, X, df_sp["fen4"].to_numpy())
        split_betas.append(res["beta"])
        split_pvals.append(res["p"])

    B_arr = np.vstack(split_betas)
    P_arr = np.vstack(split_pvals)
    cnames = ["intercept", "gap10", "r_num", "gap_x_r", "top1_share_A", "sf_match_A"]
    split_summary = {}
    for j, cn in enumerate(cnames):
        split_summary[cn] = {
            "mean_beta": float(np.mean(B_arr[:, j])),
            "split_sd": float(np.std(B_arr[:, j], ddof=1)),
            "ci_lo_across_splits": float(np.quantile(B_arr[:, j], 0.025)),
            "ci_hi_across_splits": float(np.quantile(B_arr[:, j], 0.975)),
            "median_p": float(np.median(P_arr[:, j])),
            "frac_p_lt_0_05": float(np.mean(P_arr[:, j] < 0.05)),
        }

    # Leave-one-month-out popularity (if round2_req2_fen_month_moves.json exists)
    lomo_summary = None
    mo_path = DATA_DIR / "round2_req2_fen_month_moves.json"
    if mo_path.exists():
        mo_map: Dict[str, Dict[str, int]] = json.loads(mo_path.read_text(encoding="utf-8"))
        months = sorted({k.split("||")[0] for k in mo_map})
        # Aggregate per (mo, fen4, br)
        by_mfb: Dict[tuple, Counter] = {}
        for k, d in mo_map.items():
            mo, f, br = k.split("||")
            by_mfb[(mo, f, br)] = Counter(d)
        sf_best_map = df_sf.set_index("fen4")["sf_best_move"].to_dict()
        sf_gap_map = df_sf.set_index("fen4")["sf_delta_12"].to_dict()
        hmax_map = df_fen.groupby("fen4")["H_max"].first().to_dict()

        lomo_rows = []
        for held_mo in months:
            for f in surv_fens:
                for b in ORDER:
                    cnt_test = by_mfb.get((held_mo, f, b), Counter())
                    if sum(cnt_test.values()) < 30:
                        continue
                    cnt_train = Counter()
                    for tr_mo in months:
                        if tr_mo != held_mo:
                            cnt_train += by_mfb.get((tr_mo, f, b), Counter())
                    if sum(cnt_train.values()) < 50:
                        continue
                    top_m, top_n = max(cnt_train.items(), key=lambda kv: kv[1])
                    h_test = entropy_grassberger(list(cnt_test.values()))
                    lomo_rows.append({
                        "held_month": held_mo,
                        "fen4": f,
                        "r_num": r_map[b],
                        "gap10": float(sf_gap_map[f]) / 10.0,
                        "H_norm_held": h_test / float(hmax_map[f]),
                        "top1_share_train": top_n / sum(cnt_train.values()),
                        "sf_match_train": 1.0 if top_m == sf_best_map[f] else 0.0,
                    })
        if lomo_rows:
            df_lomo = pd.DataFrame(lomo_rows)
            df_lomo["gap_x_r"] = df_lomo["gap10"] * df_lomo["r_num"]
            xcols = ["gap10", "r_num", "gap_x_r", "top1_share_train", "sf_match_train"]
            X = np.column_stack([np.ones(len(df_lomo))] + [df_lomo[c].to_numpy(dtype=np.float64) for c in xcols])
            y = df_lomo["H_norm_held"].to_numpy(dtype=np.float64)
            res_l = fit_random_intercept_lmm(y, X, df_lomo["fen4"].to_numpy())
            lomo_summary = {
                "n_rows": len(df_lomo),
                "n_fens": int(df_lomo["fen4"].nunique()),
                "icc": float(res_l["icc"]),
                "terms": {
                    cn: {"beta": float(res_l["beta"][j]), "se": float(res_l["se"][j]), "p": float(res_l["p"][j])}
                    for j, cn in enumerate(["intercept"] + xcols)
                },
            }

    return {
        "n_fens_surviving_N100": len(surv_fens),
        "n_splits": n_splits,
        "random_50_50_split_lmm": split_summary,
        "leave_one_month_out_lmm": lomo_summary,
    }


def run_paired_estimator_diffs() -> dict:
    df_cat = pd.read_csv(DATA_DIR / "stage_d_category_entropy.csv")
    rng = np.random.default_rng(20261224)
    pairs = [
        ("Grassberger - MLE", df_cat["H_grassberger"] - df_cat["H_mle"]),
        ("Miller-Madow - MLE", df_cat["H_mm"] - df_cat["H_mle"]),
        ("Chao-Shen - Grassberger", df_cat["H_chao_shen"] - df_cat["H_grassberger"]),
    ]
    rows = []
    for name, s in pairs:
        arr = s.to_numpy(dtype=np.float64)
        b_means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(1000)]
        rows.append({
            "comparison": name,
            "mean_diff": float(np.mean(arr)),
            "sd_diff": float(np.std(arr, ddof=1)),
            "ci_lo": float(np.quantile(b_means, 0.025)),
            "ci_hi": float(np.quantile(b_means, 0.975)),
            "max_abs_diff": float(np.max(np.abs(arr))),
        })
    pd.DataFrame(rows).to_csv(DATA_DIR / "round2_req6_paired_est_diffs.csv", index=False)
    return {"paired_estimator_diffs": rows}


def main() -> None:
    res_split = run_split_sample_lmm()
    res_est = run_paired_estimator_diffs()
    out = {**res_split, **res_est}
    (DATA_DIR / "round2_req2_req6_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
