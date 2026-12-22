# Chess Move-Choice Shannon Entropy

A reproducible Python pipeline measuring how the discrete Shannon entropy (in bits) of human chess move choices varies with move number (ply), player rating bracket, time control, and Stockfish engine best-move clarity across bounded multi-month Lichess archives.

![Pipeline Overview](Results/figures/fig0_pipeline_diagram.png)

## Project Structure

- `Code/entropy_estimators.py` — Discrete Shannon entropy estimators (Plug-in MLE, Miller–Madow, Grassberger, Chao–Shen) and multinomial bootstrap confidence intervals.
- `Code/validate_estimators.py` — Stage C synthetic benchmark across Uniform, Zipf ($s=1.15$), and Peaked distributions.
- `Code/stream_lichess_entropy.py` — Bounded multi-month `zstandard` streaming from Lichess standard rated archives (`< 500 MB` cap; Rapid & Blitz only; `clk >= 30 s` filter; `N >= 50` gate).
- `Code/stress_tests_entropy.py` — Stage E stress tests: equal-$N$ subsampling, estimator sensitivity, Blitz vs. Rapid, cross-month consistency, and exact-FEN sparsity audit.
- `Code/stockfish_and_external_checks.py` — Lichess Stockfish Cloud Eval (`multiPv=5`) analysis on recurring FENs and independent out-of-sample `2023-01` archive + embedded PGN `[%eval]` check.
- `Code/make_figures.py` — Generates diagnostic and empirical figures.
- `Code/build_manuscript_pdf.py` — Compiles the local manuscript PDF (not tracked in this repository).
- `Code/tests/test_entropy.py` — `pytest` unit and regression suite (8 tests).

## Verified Key Findings

1. **Finite-Sample Bias Correction (`Code/validate_estimators.py`):**
   On synthetic Zipf ($s=1.15$, $K=35$, $H_{\text{true}} = 3.934$ bits) at $N=50$ (400 trials), plug-in MLE exhibits `-0.501` bits bias (RMSE `0.564`), whereas Grassberger reduces bias to `-0.095` bits (RMSE `0.328`) and Chao–Shen to `-0.040` bits (RMSE `0.308`). Multinomial bootstrap 95% CIs under-cover Zipf at small $N$ (`45.5%` at $N=50$, `61.0%` at $N=100$).

   ![Synthetic Validation](Results/figures/fig1_stage_c_validation.png)

2. **Multi-Month Bounded Lichess Analysis (`Code/stream_lichess_entropy.py`):**
   Streaming `20.0 MB` compressed prefixes from five archives (`2016-06`, `2019-03`, `2021-09`, `2024-05`, `2026-10`; `100.0 MB` primary total) retained `214,167` rated Rapid/Blitz games and `12,304,002` plies (`376,245` plies skipped with `< 30 s` clock). Move-category entropy rises from ply 1 (`~1.60` bits) into the early middlegame (`~3.35–3.45` bits) and shows severe exact-FEN sparsity (`3,667` cells kept at $N \ge 50$ vs. `1,431,397` excluded, `0.26%` retention).

   ![Entropy vs Ply](Results/figures/fig3_entropy_vs_ply.png)

3. **Equal-$N$ Rating Gradient & Stress Tests (`Code/stress_tests_entropy.py`):**
   Holding sample size fixed at $N = 500$ (200 replicates, early plies), mean `H_Grassberger` declines monotonically with rating from `2.950` bits (`<1200`) to `2.772` bits (`2100+`). Estimator means across 160 category cells agree within `0.0005` bits (`3.1424–3.1429` bits), Blitz (`3.1364` bits) and Rapid (`3.1494` bits) are closely aligned, and an independent 6th archive (`2023-01`, `20.0 MB`, cumulative `120.0 MB` total) yields `3.1394` bits.

   ![Equal-N Rating Gradient](Results/figures/fig7_equal_n_rating_gradient.png)

4. **Stockfish Multi-PV & `[%eval]` Baselines (`Code/stockfish_and_external_checks.py`):**
   Across `155` recurring exact-FENs present in all five rating brackets (`775` rows, mean Stockfish Cloud Eval depth `52.1`), human normalized entropy correlates negatively with Stockfish's top-two move gap $\Delta_{12}$ (Spearman $r = -0.274$, $p = 8.48 \times 10^{-15}$ overall; $-0.386$ at `2100+`). In `2023-01` embedded `[%eval]` PGNs (`4,403` games, `249,204` plies), mean centipawn loss falls monotonically from `103.0 cp` (`<1200`) to `46.7 cp` (`2100+`).

   ![Stockfish Baselines](Results/figures/fig6_stockfish_entropy.png)

## Setup & Execution

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Run unit & regression tests
.venv/bin/pytest Code/tests/test_entropy.py -v

# 2. Run synthetic estimator validation
PYTHONPATH=Code .venv/bin/python Code/validate_estimators.py

# 3. Stream bounded Lichess chunks & run stress/Stockfish checks
PYTHONPATH=Code .venv/bin/python Code/stream_lichess_entropy.py
PYTHONPATH=Code .venv/bin/python Code/stress_tests_entropy.py
PYTHONPATH=Code .venv/bin/python Code/stockfish_and_external_checks.py
PYTHONPATH=Code .venv/bin/python Code/make_figures.py
```

*Note: Raw/generated datasets, books, papers, and manuscript drafts/PDFs are intentionally excluded from version control via `.gitignore`.*
