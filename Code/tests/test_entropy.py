"""Automated pytest suite verifying mathematical entropy identities and estimators."""

import math
import numpy as np
import pytest

from entropy_estimators import (
    bootstrap_entropy_ci,
    entropy_chao_shen,
    entropy_grassberger,
    entropy_miller_madow,
    entropy_mle,
    exact_shannon_entropy,
)


def test_deterministic_zero_entropy():
    assert exact_shannon_entropy([1.0, 0.0, 0.0]) == pytest.approx(0.0, abs=1e-12)
    assert entropy_mle([100]) == pytest.approx(0.0, abs=1e-12)
    assert entropy_miller_madow([100]) == pytest.approx(0.0, abs=1e-12)
    assert entropy_chao_shen([100]) == pytest.approx(0.0, abs=1e-12)


def test_uniform_maximum_entropy():
    for K in [2, 4, 8, 16, 32]:
        p = [1.0 / K] * K
        assert exact_shannon_entropy(p) == pytest.approx(math.log2(K), rel=1e-12)
        counts = [1000] * K
        assert entropy_mle(counts) == pytest.approx(math.log2(K), rel=1e-12)
        assert entropy_miller_madow(counts) >= entropy_mle(counts)


def test_binary_entropy_known_value():
    # p = (0.5, 0.5) -> 1 bit; p = (0.25, 0.75) -> 2 - 0.75*log2(3) ~= 0.8112781245
    assert exact_shannon_entropy([0.5, 0.5]) == pytest.approx(1.0, abs=1e-12)
    expected = 2.0 - 0.75 * math.log2(3.0)
    assert exact_shannon_entropy([0.25, 0.75]) == pytest.approx(expected, abs=1e-12)


def test_bias_correction_reduces_negative_bias_on_zipf():
    rng = np.random.default_rng(12345)
    ranks = np.arange(1, 36, dtype=np.float64)
    p = ranks ** (-1.1)
    p /= p.sum()
    h_true = exact_shannon_entropy(p)

    # Small sample N = 40
    draws = rng.multinomial(40, p, size=300)
    mle_mean = np.mean([entropy_mle(d) for d in draws])
    mm_mean = np.mean([entropy_miller_madow(d) for d in draws])
    gb_mean = np.mean([entropy_grassberger(d) for d in draws])
    cs_mean = np.mean([entropy_chao_shen(d) for d in draws])

    # MLE must exhibit negative bias by Jensen's inequality
    assert mle_mean < h_true - 0.1
    # All bias-corrected estimators should reduce the negative bias relative to MLE
    assert abs(mm_mean - h_true) < abs(mle_mean - h_true)
    assert abs(gb_mean - h_true) < abs(mle_mean - h_true)
    assert abs(cs_mean - h_true) < abs(mle_mean - h_true)


def test_bootstrap_ci_brackets_point_estimate():
    counts = [40, 25, 15, 10, 5, 3, 1, 1]
    pt, lo, hi = bootstrap_entropy_ci(counts, estimator="grassberger", n_boot=200)
    assert lo <= pt <= hi
    assert hi - lo > 0.0


def test_empty_counts_return_nan():
    assert math.isnan(entropy_mle([]))
    assert math.isnan(entropy_grassberger([]))
    assert math.isnan(entropy_chao_shen([]))


def test_shannon_grouping_axiom_worked_example():
    # 5-bucket worked example vs splitting the 0.07 tail across 16 equally likely moves
    p_grouped = [0.45, 0.30, 0.10, 0.08, 0.07]
    p_split = [0.45, 0.30, 0.10, 0.08] + [0.07 / 16.0] * 16
    h_grouped = exact_shannon_entropy(p_grouped)
    h_split = exact_shannon_entropy(p_split)
    assert h_split == pytest.approx(h_grouped + 0.07 * math.log2(16.0), abs=1e-12)


def test_stockfish_eval_helpers_and_data_gates():
    from pathlib import Path
    import json
    import pandas as pd
    from stockfish_and_external_checks import eval_to_cp_white, pv_score_cp

    assert eval_to_cp_white("+0.45") == pytest.approx(45.0)
    assert eval_to_cp_white("#3") == pytest.approx(1000.0)
    assert eval_to_cp_white("#-2") == pytest.approx(-1000.0)
    assert pv_score_cp({"cp": 35}, white_to_move=True) == pytest.approx(35.0)
    assert pv_score_cp({"cp": 35}, white_to_move=False) == pytest.approx(-35.0)

    root = Path(__file__).resolve().parent.parent.parent
    df_cat = pd.read_csv(root / "Data" / "stage_d_category_entropy.csv")
    df_fen = pd.read_csv(root / "Data" / "stage_d_fen_entropy.csv")
    assert (df_cat["N"] >= 50).all()
    assert (df_fen["N"] >= 50).all()

    sf_sum = json.loads((root / "Data" / "stage_e_stockfish_summary.json").read_text(encoding="utf-8"))
    assert sf_sum["cumulative_downloaded_bytes_all_stages"] < 500 * 1024 * 1024
    assert sf_sum["stockfish_cloud_eval"]["cloud_eval_hits"] >= 100


def test_manuscript_pdf_embeds_all_figures():
    from pathlib import Path
    import fitz

    root = Path(__file__).resolve().parent.parent.parent
    pdf_path = root / "Results" / "manuscript.pdf"
    assert pdf_path.exists()
    doc = fitz.open(str(pdf_path))
    assert len(doc) >= 9
    total_imgs = sum(len(p.get_images(full=True)) for p in doc)
    assert total_imgs >= 12
    full_txt = "\n".join(p.get_text() for p in doc)
    assert "Missing figure" not in full_txt
    assert "AI Disclosure" not in full_txt
    assert "UNVERIFIED" not in full_txt
    assert "unverified" not in full_txt.lower()
    assert "Code & Repository References" in full_txt
    link_uris = [l.get("uri", "") for p in doc for l in p.get_links()]
    assert len(link_uris) >= 5
    assert any("github.com/aditya-projs/chess-move-entropy" in u for u in link_uris)
    assert pdf_path.stat().st_size < 15 * 1024 * 1024


def test_coarse_position_descriptor():
    import chess
    from restream_microdata_analysis import coarse_position_descriptor

    b = chess.Board()
    assert coarse_position_descriptor(b) == "FullMat_NoChk_Cas"
    b_chk = chess.Board("4k3/8/8/8/8/8/4R3/4K3 b - - 0 1")
    assert coarse_position_descriptor(b_chk) == "EndMat_Chk_NoCas"


def test_round2_subsample_and_artifacts():
    from pathlib import Path
    import json
    import pandas as pd
    from round2_equal_n_fen import subsample_counts_no_replace

    rng = np.random.default_rng(123)
    cnt = {"e2e4": 120, "d2d4": 80, "g1f3": 30, "c2c4": 20}
    draw = subsample_counts_no_replace(cnt, 100, rng)
    assert int(draw.sum()) == 100
    assert np.all(draw >= 0)
    assert draw[0] <= 120 and draw[1] <= 80 and draw[2] <= 30 and draw[3] <= 20

    root = Path(__file__).resolve().parent.parent.parent
    r1 = json.loads((root / "Data" / "round2_req1_summary.json").read_text(encoding="utf-8"))
    assert r1["N100"]["n_fens_surviving_all5"] == 79
    r7 = json.loads((root / "Data" / "round2_req7_sampling_summary.json").read_text(encoding="utf-8"))
    assert r7["cumulative_project_mb"] < 500.0
    mi = pd.read_csv(root / "Data" / "round2_req4_mi_b2000.csv")
    assert (mi["B_perm"] == 2000).all()


def test_new_ci_methods_and_lmm_recovery():
    from entropy_estimators import coverage_adjusted_bootstrap_ci, jackknife_entropy_ci
    from stage_e_rigorous_stats import bh_fdr, fit_random_intercept_lmm

    counts = [40, 20, 10, 5, 3, 2, 1, 1, 1, 1]
    pt_c, lo_c, hi_c = coverage_adjusted_bootstrap_ci(counts, estimator="grassberger", n_boot=100)
    pt_j, lo_j, hi_j = jackknife_entropy_ci(counts, estimator="grassberger")
    assert lo_c <= pt_c <= hi_c
    assert lo_j <= pt_j <= hi_j

    rng = np.random.default_rng(77)
    G = 40
    m = 5
    groups = np.repeat(np.arange(G), m)
    x = rng.normal(size=G * m)
    u = np.repeat(rng.normal(scale=0.5, size=G), m)
    y = 1.0 - 0.8 * x + u + rng.normal(scale=0.1, size=G * m)
    X = np.column_stack([np.ones(G * m), x])
    res = fit_random_intercept_lmm(y, X, groups)
    assert abs(res["beta"][1] - (-0.8)) < 0.08
    assert res["icc"] > 0.7

    q_vals = bh_fdr([0.001, 0.02, 0.5])
    assert q_vals[0] <= q_vals[1] <= q_vals[2]




