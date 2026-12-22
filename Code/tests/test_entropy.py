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
    assert total_imgs == 12
    full_txt = "\n".join(p.get_text() for p in doc)
    assert "Missing figure" not in full_txt



