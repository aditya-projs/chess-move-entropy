"""Uncertainty analysis and stress tests for Lichess Shannon entropy.

Runs:
1. Equal-N subsampling across rating brackets (controlling for sample-size bias).
2. Estimator sensitivity (MLE, Miller-Madow, Grassberger, Chao-Shen) on empirical counts.
3. Blitz vs. Rapid entropy comparison.
4. Cross-month consistency across sampled Lichess archives.
5. Negative-result audit of middlegame exact-position sparsity and attrition.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "Code") not in sys.path:
    sys.path.insert(0, str(ROOT / "Code"))

from entropy_estimators import (
    entropy_chao_shen,
    entropy_grassberger,
    entropy_miller_madow,
    entropy_mle,
)

DATA_DIR = ROOT / "Data"


def main() -> None:
    cat_path = DATA_DIR / "stage_d_category_entropy.csv"
    month_path = DATA_DIR / "stage_d_month_entropy.csv"
    fen_path = DATA_DIR / "stage_d_fen_entropy.csv"
    counts_path = DATA_DIR / "stage_d_cat_counts.json"
    summary_path = DATA_DIR / "stage_d_summary.json"

    if not cat_path.exists() or not counts_path.exists():
        print("Required input outputs not found; skipping stress tests.")
        return

    df_cat = pd.read_csv(cat_path)
    raw_counts: Dict[str, Dict[str, int]] = json.loads(counts_path.read_text(encoding="utf-8"))
    summary_d = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    if df_cat.empty:
        print("Category table is empty (likely download error); writing empty stress summary.")
        (DATA_DIR / "stage_e_summary.json").write_text(
            json.dumps({"status": "empty_stage_d", "stage_d_status": summary_d.get("months", [])}, indent=2),
            encoding="utf-8",
        )
        return

    # 1. Equal-N subsampling across rating brackets (pooled over Blitz+Rapid, ply_bin in 1..21)
    rng = np.random.default_rng(20261223)
    bracket_pools: Dict[str, Dict[str, int]] = {}
    for key, cnt in raw_counts.items():
        tc, br, pb = key.split("|")
        if int(pb) > 21:
            continue
        pool = bracket_pools.setdefault(br, {})
        for k, v in cnt.items():
            pool[k] = pool.get(k, 0) + int(v)

    min_pool_n = min((sum(v.values()) for v in bracket_pools.values()), default=0)
    target_n = min(500, min_pool_n)
    sub_rows: List[dict] = []
    if target_n >= 50:
        for br, pool in sorted(bracket_pools.items()):
            cats = list(pool.keys())
            probs = np.array([pool[c] for c in cats], dtype=np.float64)
            probs /= probs.sum()
            n_rep = 200
            draws = rng.multinomial(target_n, probs, size=n_rep)
            gb_vals = [entropy_grassberger(d) for d in draws]
            mle_vals = [entropy_mle(d) for d in draws]
            sub_rows.append({
                "rating_bracket": br,
                "target_N": target_n,
                "H_grassberger_mean": float(np.mean(gb_vals)),
                "H_grassberger_sd": float(np.std(gb_vals, ddof=1)),
                "H_mle_mean": float(np.mean(mle_vals)),
                "bias_gap_bits": float(np.mean(gb_vals) - np.mean(mle_vals)),
            })
    df_sub = pd.DataFrame(sub_rows)
    df_sub.to_csv(DATA_DIR / "stage_e_equal_n_subsampling.csv", index=False)

    # 2. Estimator sensitivity summary
    est_summary = {
        "mean_H_mle": float(df_cat["H_mle"].mean()),
        "mean_H_mm": float(df_cat["H_mm"].mean()),
        "mean_H_grassberger": float(df_cat["H_grassberger"].mean()),
        "mean_H_chao_shen": float(df_cat["H_chao_shen"].mean()),
        "mean_diff_grassberger_minus_mle": float((df_cat["H_grassberger"] - df_cat["H_mle"]).mean()),
        "mean_diff_chao_shen_minus_grassberger": float((df_cat["H_chao_shen"] - df_cat["H_grassberger"]).mean()),
    }

    # 3. Blitz vs. Rapid comparison
    tc_comp = (
        df_cat.groupby("time_control", as_index=False)[["H_mle", "H_grassberger", "H_chao_shen", "N"]]
        .agg({"H_mle": "mean", "H_grassberger": "mean", "H_chao_shen": "mean", "N": "sum"})
    )
    tc_comp.to_csv(DATA_DIR / "stage_e_blitz_vs_rapid.csv", index=False)

    # 4. Cross-month consistency
    month_summary = []
    if month_path.exists():
        df_m = pd.read_csv(month_path)
        if not df_m.empty:
            g_m = df_m.groupby("month", as_index=False)["H_grassberger"].agg(["count", "mean", "std"]).reset_index()
            g_m.to_csv(DATA_DIR / "stage_e_cross_month.csv", index=False)
            month_summary = g_m.to_dict(orient="records")

    # 5. Negative-result FEN sparsity audit
    fen_kept = int(summary_d.get("fen_cells_kept", 0))
    fen_excl = int(summary_d.get("fen_cells_excluded_under_n_min", 0))
    fen_total = fen_kept + fen_excl
    fen_retention = (fen_kept / fen_total) if fen_total > 0 else 0.0

    stage_e = {
        "equal_n_target_N": target_n,
        "equal_n_results": sub_rows,
        "estimator_sensitivity": est_summary,
        "blitz_vs_rapid": tc_comp.to_dict(orient="records"),
        "cross_month_consistency": month_summary,
        "fen_sparsity_audit": {
            "fen_cells_total": fen_total,
            "fen_cells_kept_ge_n_min": fen_kept,
            "fen_cells_excluded_lt_n_min": fen_excl,
            "retention_fraction": round(fen_retention, 4),
        },
    }
    (DATA_DIR / "stage_e_summary.json").write_text(json.dumps(stage_e, indent=2), encoding="utf-8")
    print("Stress tests complete.")


if __name__ == "__main__":
    main()
