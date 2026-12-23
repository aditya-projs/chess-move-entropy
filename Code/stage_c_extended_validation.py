"""Extended validation of discrete Shannon entropy estimators.

- Full estimator comparison across Uniform, Zipf, Peaked, and chess-like heavy-tail (K > 30) distributions.
- Explicit minimum-sample bias tolerance audit (|bias| < 0.05 bits) and surviving cell counts.
- Coverage comparison of multinomial bootstrap, leave-one-out jackknife, and coverage-adjusted parametric bootstrap.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from entropy_estimators import (
    bootstrap_entropy_ci,
    coverage_adjusted_bootstrap_ci,
    entropy_chao_shen,
    entropy_grassberger,
    entropy_miller_madow,
    entropy_mle,
    exact_shannon_entropy,
    jackknife_entropy_ci,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data"


def build_distributions() -> Dict[str, np.ndarray]:
    p_unif = np.full(30, 1.0 / 30.0)
    ranks = np.arange(1, 36, dtype=np.float64)
    p_zipf = ranks ** (-1.15)
    p_zipf /= p_zipf.sum()

    p_tail = 0.6 ** np.arange(29, dtype=np.float64)
    p_peaked = np.concatenate([[0.85], 0.15 * (p_tail / p_tail.sum())])

    # Chess-like heavy-tail (K=40 legal moves: 2 main theory moves + Zipf middlegame tail)
    # Also try loading real empirical K>30 FEN distribution from task4_fen_move_vectors.json if present
    vec_path = DATA_DIR / "task4_fen_move_vectors.json"
    p_chess_emp = None
    if vec_path.exists():
        raw = json.loads(vec_path.read_text(encoding="utf-8"))
        # Find a rich K > 30 position with large N (e.g. >= 500)
        best_cnts = None
        best_score = -1
        for k, cnt_dict in raw.items():
            if len(cnt_dict) >= 31 and sum(cnt_dict.values()) >= 400:
                sc = len(cnt_dict) * 1000 + sum(cnt_dict.values())
                if sc > best_score:
                    best_score = sc
                    best_cnts = list(cnt_dict.values())
        if best_cnts is not None:
            # Smooth unseen legal tail with small 0.5 Dirichlet pseudo-count up to K=38
            arr = np.array(sorted(best_cnts, reverse=True), dtype=np.float64)
            if len(arr) < 38:
                arr = np.concatenate([arr, np.full(38 - len(arr), 0.5)])
            p_chess_emp = arr / arr.sum()

    if p_chess_emp is None:
        # Fallback analytical chess-like heavy tail K=40 (inspired by Blasius & Tonjes 2009 power-law)
        r40 = np.arange(1, 41, dtype=np.float64)
        p_chess_emp = (r40 + 0.5) ** (-1.35)
        p_chess_emp /= p_chess_emp.sum()

    return {
        "Uniform (K=30)": p_unif,
        "Zipf s=1.15 (K=35)": p_zipf,
        "Peaked / Forced (K=30)": p_peaked,
        f"Chess-like Heavy Tail (K={len(p_chess_emp)})": p_chess_emp,
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261223)
    dists = build_distributions()
    sample_sizes = [10, 25, 50, 100, 200, 500]
    n_trials = 400

    estimators = {
        "MLE (Plug-in)": entropy_mle,
        "Miller-Madow": entropy_miller_madow,
        "Grassberger": entropy_grassberger,
        "Chao-Shen": entropy_chao_shen,
    }

    rows: List[dict] = []
    for dname, probs in dists.items():
        h_true = exact_shannon_entropy(probs)
        for N in sample_sizes:
            draws = rng.multinomial(N, probs, size=n_trials)
            for ename, efn in estimators.items():
                vals = np.fromiter((efn(row) for row in draws), dtype=np.float64, count=n_trials)
                err = vals - h_true
                rows.append({
                    "distribution": dname,
                    "K": len(probs),
                    "H_true": h_true,
                    "N": N,
                    "estimator": ename,
                    "mean_est": float(np.mean(vals)),
                    "bias": float(np.mean(err)),
                    "abs_bias": float(np.abs(np.mean(err))),
                    "rmse": float(np.sqrt(np.mean(err**2))),
                })
    df_ext = pd.DataFrame(rows)
    df_ext.to_csv(DATA_DIR / "task5_extended_validation.csv", index=False)

    # Interval coverage benchmark across 3 CI methods on Zipf & Chess-like at N = 50, 100, 200
    cov_rows: List[dict] = []
    n_cov_trials = 250
    for dname in ["Zipf s=1.15 (K=35)", [k for k in dists if k.startswith("Chess-like")][0]]:
        probs = dists[dname]
        h_true = exact_shannon_entropy(probs)
        for N in [50, 100, 200]:
            draws = rng.multinomial(N, probs, size=n_cov_trials)
            hits_mult, hits_jack, hits_cov = 0, 0, 0
            w_mult, w_jack, w_cov = [], [], []
            for row in draws:
                _, lo_m, hi_m = bootstrap_entropy_ci(row, estimator="grassberger", n_boot=200, rng=rng)
                _, lo_j, hi_j = jackknife_entropy_ci(row, estimator="grassberger")
                _, lo_c, hi_c = coverage_adjusted_bootstrap_ci(row, estimator="grassberger", n_boot=200, rng=rng)
                hits_mult += int(lo_m <= h_true <= hi_m)
                hits_jack += int(lo_j <= h_true <= hi_j)
                hits_cov += int(lo_c <= h_true <= hi_c)
                w_mult.append(hi_m - lo_m)
                w_jack.append(hi_j - lo_j)
                w_cov.append(hi_c - lo_c)
            cov_rows.extend([
                {"distribution": dname, "N": N, "method": "Multinomial Bootstrap", "coverage_95": hits_mult / n_cov_trials, "mean_width": float(np.mean(w_mult))},
                {"distribution": dname, "N": N, "method": "Jackknife (LOO)", "coverage_95": hits_jack / n_cov_trials, "mean_width": float(np.mean(w_jack))},
                {"distribution": dname, "N": N, "method": "Coverage-Adjusted Parametric", "coverage_95": hits_cov / n_cov_trials, "mean_width": float(np.mean(w_cov))},
            ])
    df_cov = pd.DataFrame(cov_rows)
    df_cov.to_csv(DATA_DIR / "task5_interval_coverage.csv", index=False)

    # Minimum-sample survival audit on saved move-category and exact-position tables.
    # The exact-position table retains cells with N >= 50; compare 50 and 100 for positions
    # and 25/50/100 for move categories.
    df_cat = pd.read_csv(DATA_DIR / "stage_d_category_entropy.csv")
    df_fen = pd.read_csv(DATA_DIR / "stage_d_fen_entropy.csv")
    df_d_sum = json.loads((DATA_DIR / "stage_d_summary.json").read_text(encoding="utf-8"))
    n_min_audit = {
        "category_cells_ge_25": int((df_cat["N"] >= 25).sum()),
        "category_cells_ge_50": int((df_cat["N"] >= 50).sum()),
        "category_cells_ge_100": int((df_cat["N"] >= 100).sum()),
        "fen_cells_total_observed": int(df_d_sum["fen_cells_kept"] + df_d_sum["fen_cells_excluded_under_n_min"]),
        "fen_cells_ge_50": int((df_fen["N"] >= 50).sum()),
        "fen_cells_ge_100": int((df_fen["N"] >= 100).sum()),
    }

    # Check Grassberger |bias| < 0.05 tolerance threshold across all 4 distributions
    gb_sub = df_ext[df_ext["estimator"] == "Grassberger"]
    tol_table = gb_sub.groupby("N")["abs_bias"].max().to_dict()

    out = {
        "grassberger_max_abs_bias_by_N": {str(k): float(v) for k, v in tol_table.items()},
        "n_min_survival": n_min_audit,
        "coverage_summary": cov_rows,
    }
    (DATA_DIR / "task5_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Extended validation complete:")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
