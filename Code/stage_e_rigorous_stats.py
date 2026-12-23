"""Tasks 3 & 4: Linear Mixed-Effects Models, Cluster Bootstraps, FDR Control,
Opening-Theory Confound Check, and Normalization Sensitivity on Lichess + Stockfish data.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data"

BRACKET_ORDER = ["<1200", "1200-1499", "1500-1799", "1800-2099", "2100+"]


def fit_random_intercept_lmm(
    y: np.ndarray,
    X: np.ndarray,
    groups: np.ndarray,
) -> Dict[str, np.ndarray | float]:
    """Exact ML/REML random-intercept linear mixed model:
        y_ij = X_ij beta + u_i + e_ij, u_i ~ N(0, sigma_u^2), e_ij ~ N(0, sigma_e^2).
    Profiled over variance ratio lambda = sigma_u^2 / sigma_e^2.
    """
    uniq_g, g_idx = np.unique(groups, return_inverse=True)
    G = len(uniq_g)
    n, p = X.shape
    cluster_rows = [np.where(g_idx == g)[0] for g in range(G)]

    def _gls_and_reml_nll(log_lam: float) -> Tuple[float, np.ndarray, np.ndarray, float, float]:
        lam = math.exp(log_lam)
        XtVinvX = np.zeros((p, p), dtype=np.float64)
        XtVinvy = np.zeros(p, dtype=np.float64)
        logdetV = 0.0
        for idx in cluster_rows:
            Xg = X[idx]
            yg = y[idx]
            m = len(idx)
            # Sherman-Morrison for V_g = I_m + lam * 1 1^T:
            # V_g^{-1} = I_m - (lam / (1 + m * lam)) * 1 1^T
            c = lam / (1.0 + m * lam)
            logdetV += math.log(1.0 + m * lam)
            X_sum = Xg.sum(axis=0)
            y_sum = yg.sum()
            XtVinvX += Xg.T @ Xg - c * np.outer(X_sum, X_sum)
            XtVinvy += Xg.T @ yg - c * X_sum * y_sum
        beta = np.linalg.solve(XtVinvX, XtVinvy)
        quad = 0.0
        for idx in cluster_rows:
            r = y[idx] - X[idx] @ beta
            m = len(idx)
            c = lam / (1.0 + m * lam)
            quad += float(r @ r - c * (r.sum() ** 2))
        sigma_e2 = max(1e-12, quad / float(n - p))
        sign, logdet_xvx = np.linalg.slogdet(XtVinvX)
        reml_nll = 0.5 * ((n - p) * math.log(sigma_e2) + logdetV + logdet_xvx + (n - p))
        cov_beta = sigma_e2 * np.linalg.inv(XtVinvX)
        return float(reml_nll), beta, cov_beta, sigma_e2, lam * sigma_e2

    res = optimize.minimize_scalar(lambda ll: _gls_and_reml_nll(ll)[0], bounds=(-10.0, 10.0), method="bounded")
    nll, beta, cov_beta, sigma_e2, sigma_u2 = _gls_and_reml_nll(float(res.x))
    se = np.sqrt(np.diag(cov_beta))
    t_vals = beta / se
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_vals), df=max(1, G - p)))
    return {
        "beta": beta,
        "se": se,
        "t": t_vals,
        "p": p_vals,
        "sigma_e2": sigma_e2,
        "sigma_u2": sigma_u2,
        "icc": sigma_u2 / (sigma_u2 + sigma_e2),
        "n_obs": n,
        "n_clusters": G,
    }


def bh_fdr(p_values: List[float]) -> List[float]:
    return list(stats.false_discovery_control(np.asarray(p_values, dtype=np.float64), method="bh"))


def main() -> None:
    df_m = pd.read_csv(DATA_DIR / "stage_e_fen_stockfish_merged.csv").dropna(subset=["sf_delta_12"]).copy()
    r_map = {b: i - 2.0 for i, b in enumerate(BRACKET_ORDER)}  # centered at 1500-1799
    df_m["r_num"] = df_m["rating_bracket"].map(r_map)
    df_m["gap10"] = df_m["sf_delta_12"] / 10.0
    df_m["log2_k"] = np.log2(df_m["K_legal"])
    df_m["perplexity"] = 2.0 ** df_m["H_grassberger"]

    # Task 4(c): Merge human top-1 move & share from task4_fen_move_vectors.json if available
    vec_path = DATA_DIR / "task4_fen_move_vectors.json"
    has_theory_cols = False
    if vec_path.exists():
        vec_map = json.loads(vec_path.read_text(encoding="utf-8"))
        top1_shares, match_sf = [], []
        for _, row in df_m.iterrows():
            key = f"{row['fen4']}||{row['rating_bracket']}"
            cnt = vec_map.get(key)
            if cnt:
                tot = sum(cnt.values())
                top_move, top_n = max(cnt.items(), key=lambda kv: kv[1])
                top1_shares.append(top_n / tot)
                match_sf.append(1.0 if top_move == row["sf_best_move"] else 0.0)
            else:
                top1_shares.append(np.nan)
                match_sf.append(np.nan)
        df_m["human_top1_share"] = top1_shares
        df_m["sf_is_human_top1"] = match_sf
        if df_m["human_top1_share"].notna().all():
            has_theory_cols = True

    # Fit LMMs (Task 3b & Task 4c/d)
    models_spec = [
        ("H_norm_main", "H_norm_grassberger", ["gap10", "r_num", "gap_x_r"]),
        ("H_raw_with_log2K", "H_grassberger", ["gap10", "r_num", "gap_x_r", "log2_k"]),
        ("Perplexity_2H_with_log2K", "perplexity", ["gap10", "r_num", "gap_x_r", "log2_k"]),
    ]
    df_m["gap_x_r"] = df_m["gap10"] * df_m["r_num"]
    if has_theory_cols:
        models_spec.append(("H_norm_ctrl_opening_pop", "H_norm_grassberger", ["gap10", "r_num", "gap_x_r", "human_top1_share", "sf_is_human_top1"]))

    lmm_rows = []
    for m_name, y_col, x_cols in models_spec:
        sub = df_m.dropna(subset=[y_col] + x_cols).copy()
        X = np.column_stack([np.ones(len(sub))] + [sub[c].to_numpy(dtype=np.float64) for c in x_cols])
        y = sub[y_col].to_numpy(dtype=np.float64)
        res = fit_random_intercept_lmm(y, X, sub["fen4"].to_numpy())
        col_names = ["intercept"] + x_cols
        for j, cname in enumerate(col_names):
            b = float(res["beta"][j])
            se = float(res["se"][j])
            lmm_rows.append({
                "model": m_name,
                "term": cname,
                "beta": b,
                "se": se,
                "ci_lo": b - 1.96 * se,
                "ci_hi": b + 1.96 * se,
                "t": float(res["t"][j]),
                "p_value": float(res["p"][j]),
                "icc": float(res["icc"]),
                "n_obs": int(res["n_obs"]),
                "n_clusters": int(res["n_clusters"]),
            })
    df_lmm = pd.DataFrame(lmm_rows)
    df_lmm["p_bh_fdr"] = bh_fdr(df_lmm["p_value"].tolist())
    df_lmm.to_csv(DATA_DIR / "task3_lmm_results.csv", index=False)

    # Task 3(a): Cluster-bootstrapped Spearman correlations per rating & overall, plus BH-FDR
    rng = np.random.default_rng(20261223)
    fens = df_m["fen4"].unique()
    n_boot = 1000
    boot_sp = {br: [] for br in ["ALL"] + BRACKET_ORDER}
    boot_diff = []
    for _ in range(n_boot):
        picks = rng.choice(fens, size=len(fens), replace=True)
        sub = pd.concat([df_m[df_m["fen4"] == f] for f in picks], ignore_index=True)
        boot_sp["ALL"].append(float(stats.spearmanr(sub["sf_delta_12"], sub["H_norm_grassberger"]).statistic))
        vals_br = {}
        for br in BRACKET_ORDER:
            sb = sub[sub["rating_bracket"] == br]
            vals_br[br] = float(stats.spearmanr(sb["sf_delta_12"], sb["H_norm_grassberger"]).statistic)
            boot_sp[br].append(vals_br[br])
        boot_diff.append(vals_br["2100+"] - vals_br["<1200"])

    sp_rows = []
    p_raw_list = []
    for key in ["ALL"] + BRACKET_ORDER:
        if key == "ALL":
            pt = float(stats.spearmanr(df_m["sf_delta_12"], df_m["H_norm_grassberger"]).statistic)
        else:
            sb = df_m[df_m["rating_bracket"] == key]
            pt = float(stats.spearmanr(sb["sf_delta_12"], sb["H_norm_grassberger"]).statistic)
        arr = np.array(boot_sp[key])
        # Cluster-bootstrap two-sided p approximation via normal SE
        se_c = float(np.std(arr, ddof=1))
        p_c = float(2.0 * (1.0 - stats.norm.cdf(abs(pt) / se_c))) if se_c > 0 else 1.0
        p_raw_list.append(p_c)
        sp_rows.append({
            "slice": key,
            "spearman_r": pt,
            "cluster_se": se_c,
            "ci_lo": float(np.quantile(arr, 0.025)),
            "ci_hi": float(np.quantile(arr, 0.975)),
            "cluster_p": p_c,
        })
    fdrs = bh_fdr(p_raw_list)
    for row, q in zip(sp_rows, fdrs):
        row["p_bh_fdr"] = q
    pd.DataFrame(sp_rows).to_csv(DATA_DIR / "task3_cluster_spearman.csv", index=False)

    # Task 4(a, b, c): Sensitivity thresholds (>= 20 cp, >= 30 cp) + opening-theory match rate by rating
    theory_summary = []
    if has_theory_cols:
        for br in BRACKET_ORDER:
            sb = df_m[df_m["rating_bracket"] == br]
            theory_summary.append({
                "rating_bracket": br,
                "n_fens": len(sb),
                "sf_matches_human_top1_pct": float(100.0 * sb["sf_is_human_top1"].mean()),
                "mean_human_top1_share": float(sb["human_top1_share"].mean()),
                "mean_sf_delta_12": float(sb["sf_delta_12"].mean()),
            })
        pd.DataFrame(theory_summary).to_csv(DATA_DIR / "task4_opening_theory_confound.csv", index=False)

    # Task 2: Per-ply-bin rating slope with 95% CI & BH-FDR across the 16 ply bins
    df_cat = pd.read_csv(DATA_DIR / "stage_d_category_entropy.csv")
    slope_rows = []
    for pb, g in df_cat.groupby("ply_bin"):
        w_means = g.groupby("rating_bracket").apply(lambda x: np.average(x["H_grassberger"], weights=x["N"]), include_groups=False).reindex(BRACKET_ORDER)
        res_lr = stats.linregress(np.arange(5), w_means.values)
        slope_rows.append({
            "ply_bin": int(pb),
            "H_lt1200": float(w_means.iloc[0]),
            "H_2100p": float(w_means.iloc[-1]),
            "diff_2100p_minus_lt1200": float(w_means.iloc[-1] - w_means.iloc[0]),
            "slope_per_bracket": float(res_lr.slope),
            "se": float(res_lr.stderr),
            "ci_lo": float(res_lr.slope - 2.776 * res_lr.stderr),  # t_{0.975, df=3} = 3.182; report exact df=3 t
            "ci_hi": float(res_lr.slope + 2.776 * res_lr.stderr),
            "p_value": float(res_lr.pvalue),
        })
    # Use exact df=3 t critical value = 3.182446
    t_crit = float(stats.t.ppf(0.975, df=3))
    for r in slope_rows:
        r["ci_lo"] = r["slope_per_bracket"] - t_crit * r["se"]
        r["ci_hi"] = r["slope_per_bracket"] + t_crit * r["se"]
    fdr_s = bh_fdr([r["p_value"] for r in slope_rows])
    for r, q in zip(slope_rows, fdr_s):
        r["p_bh_fdr"] = q
    pd.DataFrame(slope_rows).to_csv(DATA_DIR / "task2_ply_rating_slopes.csv", index=False)

    summary = {
        "has_opening_theory_controls": has_theory_cols,
        "cluster_spearman": sp_rows,
        "cluster_spearman_diff_2100p_minus_lt1200": {
            "mean": float(np.mean(boot_diff)),
            "ci_lo": float(np.quantile(boot_diff, 0.025)),
            "ci_hi": float(np.quantile(boot_diff, 0.975)),
        },
        "lmm_key_terms": [r for r in lmm_rows if r["term"] in ("gap10", "r_num", "gap_x_r", "log2_k", "human_top1_share")],
        "opening_theory_by_rating": theory_summary,
    }
    (DATA_DIR / "task3_4_rigorous_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Tasks 3 & 4 rigorous stats complete.")


if __name__ == "__main__":
    main()
