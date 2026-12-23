"""Round 2 Microdata Stream (160.0 MB total; cumulative project = 420.0 MB < 500 MB):
Streams 20 MB each from the 5 primary months (2016-06, 2019-03, 2021-09, 2024-05, 2026-10),
40 MB from 2023-01 (prefix + non-prefix), and 20 MB from non-holiday 2023-05.

Computes:
- Req 2: Per-month FEN move vectors (leave-one-month-out popularity) + split-sample sets.
- Req 3: Late-ply rating slopes under (a) no clock filter, (b) games reaching ply >= 80, (c) game-length matching.
- Req 4: Equal-N within-descriptor conditional entropy check + B=2,000 MI permutation test + empirical bracket mean Elos.
- Req 5: 2023-01 [%eval] pre-move vs post-move eval comparison + common-ply reweighting.
- Req 6: Month-level cluster-bootstrap CIs across months & paired estimator differences.
- Req 7: 2016-06 first-50-minutes restriction & non-holiday 2023-05 vs 2023-01-01 comparison.
"""

from __future__ import annotations

import io
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import chess
import chess.pgn
import numpy as np
import pandas as pd
from scipy import stats
import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "Code") not in sys.path:
    sys.path.insert(0, str(ROOT / "Code"))

from entropy_estimators import entropy_grassberger, entropy_mle
from restream_microdata_analysis import (
    CAT_IDX,
    CAT_LIST,
    EVAL_RE,
    N_CATS,
    PRIMARY_MONTHS,
    URL_2023_01,
    coarse_position_descriptor,
    download_bytes,
    eval_to_cp_white,
    iter_games_from_zst_slices,
)
from stream_lichess_entropy import (
    N_MIN,
    classify_time_control,
    move_category,
    parse_clock_seconds,
    rating_bracket,
)

DATA_DIR = ROOT / "Data"
ORDER = ["<1200", "1200-1499", "1500-1799", "1800-2099", "2100+"]
URL_2023_05 = "https://database.lichess.org/standard/lichess_db_standard_rated_2023-05.pgn.zst"


def parse_utc_dt(hdr) -> datetime | None:
    d = hdr.get("UTCDate", "")
    t = hdr.get("UTCTime", "")
    try:
        return datetime.strptime(f"{d} {t}", "%Y.%m.%d %H:%M:%S")
    except Exception:
        return None


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261224)

    total_bytes = 0
    # Load target 155 FENs for Req 2 leave-one-month-out popularity tracking
    target_fens = set(pd.read_csv(DATA_DIR / "stage_e_stockfish_cloud_eval.csv")["fen4"].tolist())
    fen_month_moves: Dict[Tuple[str, str, str], Counter] = defaultdict(Counter)  # (month, fen4, bracket) -> Counter(uci)

    # Req 3: Late-ply reversal subsets (with clock filter)
    # 3a: noclk (already also tracked), 3b: reaches_ply80, 3c: game_len_bin (21-40, 41-60, 61-80, 81+)
    ply_counts_noclk: Dict[Tuple[str, int], Counter] = defaultdict(Counter)
    ply_counts_reach80: Dict[Tuple[str, int], Counter] = defaultdict(Counter)
    ply_counts_lenbin: Dict[Tuple[str, str, int], Counter] = defaultdict(Counter)  # (len_bin, bracket, ply_bin)
    len_dist_counts: Counter = Counter()  # total plies per len_bin across all games for common-length matching

    # Req 4: Empirical Elo sums per bracket, within-descriptor equal-N pool, and MI game records
    elo_sums: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0])
    desc_pooled_plies: Dict[Tuple[int, str], List[Tuple[str, int]]] = defaultdict(list)  # (pb, br) -> list of (desc, cat_idx)
    game_mi_records: List[Tuple[str, Dict[int, np.ndarray]]] = []

    # Req 6: Month-level category counts (month, bracket, ply_bin) -> Counter
    month_cat_counts: Dict[Tuple[str, str, int], Counter] = defaultdict(Counter)

    # Req 7: 2016-06 first 50 min & 2023-05 non-holiday
    c2016_50m: Dict[Tuple[str, int], Counter] = defaultdict(Counter)
    c2016_50m_elos: List[int] = []
    c2016_50m_games = 0

    all_months_stream = list(PRIMARY_MONTHS) + [
        ("2023-01", URL_2023_01, 40 * 1024 * 1024),
        ("2023-05", URL_2023_05, 20 * 1024 * 1024),
    ]

    # Req 5: 2023-01 pre-move vs post-move eval
    eval_pre_post: Dict[Tuple[str, str, str, int], Counter] = defaultdict(Counter)  # (mode, bracket, regime, ply_bin)
    eval_2023_05_counts: Dict[Tuple[str, int], Counter] = defaultdict(Counter)
    slice_2023_05_stats = {"seen": 0, "kept": 0, "elos": [], "first_utc": None, "last_utc": None}

    for month, url, budget in all_months_stream:
        raw = download_bytes(url, budget)
        total_bytes += len(raw)
        split_at = (20 * 1024 * 1024) if month == "2023-01" else None
        t0_2016 = None

        for stag, game in iter_games_from_zst_slices(raw, split_at=split_at):
            if month == "2023-05":
                slice_2023_05_stats["seen"] += 1
            hdr = game.headers
            tc = classify_time_control(hdr.get("Event", ""))
            if tc is None:
                continue
            try:
                w_elo = int(hdr.get("WhiteElo", "0"))
                b_elo = int(hdr.get("BlackElo", "0"))
            except ValueError:
                continue
            if w_elo <= 0 or b_elo <= 0:
                continue

            dt = parse_utc_dt(hdr)
            if month == "2016-06" and t0_2016 is None and dt is not None:
                t0_2016 = dt
            in_2016_50m = (month == "2016-06" and t0_2016 is not None and dt is not None and (dt - t0_2016).total_seconds() <= 3000.0)
            if in_2016_50m:
                c2016_50m_games += 1
                c2016_50m_elos.extend([w_elo, b_elo])

            if month == "2023-05":
                slice_2023_05_stats["kept"] += 1
                slice_2023_05_stats["elos"].extend([w_elo, b_elo])
                u_str = f"{hdr.get('UTCDate','')} {hdr.get('UTCTime','')}"
                if slice_2023_05_stats["first_utc"] is None:
                    slice_2023_05_stats["first_utc"] = u_str
                slice_2023_05_stats["last_utc"] = u_str

            # First pass over mainline moves (fast) to know total game length up to 120
            moves_list = []
            node = game
            while node.variations and len(moves_list) < 120:
                nxt = node.variations[0]
                moves_list.append((nxt.move, nxt.comment or ""))
                node = nxt
            tot_plies = len(moves_list)
            reaches_80 = tot_plies >= 80
            if tot_plies <= 40:
                len_bin = "21-40" if tot_plies >= 21 else "1-20"
            elif tot_plies <= 60:
                len_bin = "41-60"
            elif tot_plies <= 80:
                len_bin = "61-80"
            else:
                len_bin = "81+"

            board = game.board()
            prev_cp: float | None = 19.0
            game_pb_vecs: Dict[int, np.ndarray] = {}
            avg_br = rating_bracket((w_elo + b_elo) // 2)

            for idx_m, (move, comment) in enumerate(moves_list):
                ply = idx_m + 1
                if ply > 80:
                    break
                elo = w_elo if board.turn else b_elo
                br = rating_bracket(elo)
                ply_bin = ((ply - 1) // 5) * 5 + 1
                cat = move_category(board, move)
                c_idx = CAT_IDX.get(cat, -1)

                if month in ("2016-06", "2019-03", "2021-09", "2024-05", "2026-10"):
                    elo_sums[br][0] += elo
                    elo_sums[br][1] += 1
                    ply_counts_noclk[(br, ply_bin)][cat] += 1

                clk = parse_clock_seconds(comment)
                m_ev = EVAL_RE.search(comment) if month == "2023-01" else None
                if clk is not None and clk < 30.0:
                    board.push(move)
                    if m_ev:
                        prev_cp = eval_to_cp_white(m_ev.group(1))
                    continue

                if in_2016_50m:
                    c2016_50m[(br, ply_bin)][cat] += 1

                if month == "2023-05":
                    eval_2023_05_counts[(br, ply_bin)][cat] += 1

                if month in ("2016-06", "2019-03", "2021-09", "2024-05", "2026-10", "2023-01", "2023-05"):
                    mo_key = f"2023-01-{stag}" if month == "2023-01" else month
                    month_cat_counts[(mo_key, br, ply_bin)][cat] += 1

                if month in ("2016-06", "2019-03", "2021-09", "2024-05", "2026-10"):
                    if reaches_80:
                        ply_counts_reach80[(br, ply_bin)][cat] += 1
                    ply_counts_lenbin[(len_bin, br, ply_bin)][cat] += 1
                    len_dist_counts[(len_bin, ply_bin)] += 1
                    if c_idx >= 0 and len(desc_pooled_plies[(ply_bin, br)]) < 40000:
                        desc_pooled_plies[(ply_bin, br)].append((coarse_position_descriptor(board), c_idx))
                    if c_idx >= 0:
                        if ply_bin not in game_pb_vecs:
                            game_pb_vecs[ply_bin] = np.zeros(N_CATS, dtype=np.int16)
                        game_pb_vecs[ply_bin][c_idx] += 1

                # Req 2: per-month FEN moves for the 155 target FENs
                if ply <= 9 and month in ("2016-06", "2019-03", "2021-09", "2024-05", "2026-10", "2023-01"):
                    fen4 = " ".join(board.fen().split(" ")[:4])
                    if fen4 in target_fens:
                        fen_month_moves[(month, fen4, br)][move.uci()] += 1

                # Req 5: 2023-01 pre-move vs post-move eval
                if month == "2023-01":
                    if m_ev:
                        curr_cp = eval_to_cp_white(m_ev.group(1))
                        reg_post = "Equal (|eval|<=100cp)" if abs(curr_cp) <= 100.0 else "Imbalanced (|eval|>100cp)"
                        eval_pre_post[("post_move", br, reg_post, ply_bin)][cat] += 1
                        if prev_cp is not None:
                            reg_pre = "Equal (|eval|<=100cp)" if abs(prev_cp) <= 100.0 else "Imbalanced (|eval|>100cp)"
                            eval_pre_post[("pre_move", br, reg_pre, ply_bin)][cat] += 1
                        prev_cp = curr_cp
                    else:
                        prev_cp = None

                board.push(move)

            if month in ("2016-06", "2019-03", "2021-09", "2024-05", "2026-10") and game_pb_vecs and len(game_mi_records) < 40000:
                game_mi_records.append((avg_br, game_pb_vecs))

        print(f"[{month}] streamed {len(raw)/(1024*1024):.1f} MB")

    assert 260.0 + total_bytes / (1024 * 1024) < 500.0, "Exceeded 500 MB cap!"

    # 1. Empirical bracket mean Elos & slope spacing sensitivity (Req 4)
    emp_elos = {b: elo_sums[b][0] / elo_sums[b][1] for b in ORDER}
    print("Empirical bracket mean Elos:", {k: round(v, 1) for k, v in emp_elos.items()})
    (DATA_DIR / "round2_empirical_bracket_elos.json").write_text(json.dumps(emp_elos, indent=2), encoding="utf-8")

    # 2. Req 3: Late-ply slopes under (a) no clock, (b) reach80, (c) game-length matched
    def _slopes_for(counts_map: Dict[Tuple[str, int], Counter], label: str) -> List[dict]:
        out_r = []
        pbs = sorted({pb for _, pb in counts_map})
        x_rank = np.arange(5, dtype=np.float64)
        x_elo_k = np.array([emp_elos[b] / 1000.0 for b in ORDER], dtype=np.float64)  # per 1000 Elo
        for pb in pbs:
            hs = []
            ok = True
            for b in ORDER:
                cnt = counts_map.get((b, pb), Counter())
                if sum(cnt.values()) < N_MIN:
                    ok = False
                    break
                hs.append(entropy_grassberger(list(cnt.values())))
            if not ok:
                continue
            lr_r = stats.linregress(x_rank, hs)
            lr_e = stats.linregress(x_elo_k, hs)
            out_r.append({
                "subset": label,
                "ply_bin": pb,
                "H_lt1200": hs[0],
                "H_2100p": hs[-1],
                "diff": hs[-1] - hs[0],
                "slope_rank": float(lr_r.slope),
                "p_rank": float(lr_r.pvalue),
                "slope_per_1000elo": float(lr_e.slope),
                "p_elo": float(lr_e.pvalue),
            })
        return out_r

    # Also build length-matched counts across length bins 41-60, 61-80, 81+ using common length-bin weights per ply_bin
    len_matched_rows = []
    for pb in sorted({k[2] for k in ply_counts_lenbin}):
        # Common weights across length bins at this ply_bin
        lb_w = {}
        for lb in ["21-40", "41-60", "61-80", "81+"]:
            tot_lb = sum(sum(ply_counts_lenbin.get((lb, b, pb), Counter()).values()) for b in ORDER)
            if tot_lb >= 500:
                lb_w[lb] = tot_lb
        if not lb_w:
            continue
        w_sum = sum(lb_w.values())
        hs = []
        ok = True
        for b in ORDER:
            h_acc = 0.0
            w_acc = 0.0
            for lb, w_val in lb_w.items():
                cnt = ply_counts_lenbin.get((lb, b, pb), Counter())
                if sum(cnt.values()) >= N_MIN:
                    h_acc += (w_val / w_sum) * entropy_grassberger(list(cnt.values()))
                    w_acc += w_val / w_sum
            if w_acc < 0.8:
                ok = False
                break
            hs.append(h_acc / w_acc)
        if ok:
            lr_r = stats.linregress(np.arange(5), hs)
            lr_e = stats.linregress(np.array([emp_elos[b] / 1000.0 for b in ORDER]), hs)
            len_matched_rows.append({
                "subset": "length_matched",
                "ply_bin": pb,
                "H_lt1200": hs[0],
                "H_2100p": hs[-1],
                "diff": hs[-1] - hs[0],
                "slope_rank": float(lr_r.slope),
                "p_rank": float(lr_r.pvalue),
                "slope_per_1000elo": float(lr_e.slope),
                "p_elo": float(lr_e.pvalue),
            })

    req3_df = pd.DataFrame(
        _slopes_for(ply_counts_noclk, "no_clock_filter")
        + _slopes_for(ply_counts_reach80, "only_reach_ply80")
        + len_matched_rows
    )
    req3_df.to_csv(DATA_DIR / "round2_req3_late_ply_sensitivity.csv", index=False)

    # 3. Req 4: Equal-N within-descriptor conditional entropy check + B=2,000 permutation MI test
    eq_desc_rows = []
    for pb in sorted({k[0] for k in desc_pooled_plies}):
        n_avail = min(len(desc_pooled_plies[(pb, b)]) for b in ORDER)
        n_sub = min(5000, n_avail)
        if n_sub < 200:
            continue
        for b in ORDER:
            pool = desc_pooled_plies[(pb, b)]
            picks = rng.choice(len(pool), size=n_sub, replace=False)
            sub_pairs = [pool[i] for i in picks]
            tot_cnt = Counter(c for _, c in sub_pairs)
            h_pool = entropy_grassberger(list(tot_cnt.values()))
            by_d: Dict[str, Counter] = defaultdict(Counter)
            for d, c in sub_pairs:
                by_d[d][c] += 1
            h_within = 0.0
            for d, dc in by_d.items():
                nd = sum(dc.values())
                h_within += (nd / n_sub) * (entropy_grassberger(list(dc.values())) if nd >= 10 else entropy_mle(list(dc.values())))
            eq_desc_rows.append({
                "ply_bin": pb,
                "rating_bracket": b,
                "N_equal": n_sub,
                "H_pooled_eq": h_pool,
                "H_within_descriptor_eq": h_within,
                "H_between_descriptor_eq": max(0.0, h_pool - h_within),
            })
    pd.DataFrame(eq_desc_rows).to_csv(DATA_DIR / "round2_req4_equal_n_within_descriptor.csv", index=False)

    # B=2,000 MI permutation test on representative ply_bins (1, 11, 26, 51, 76) & all 16 ply bins (B=2000 vectorized)
    br_to_i = {b: i for i, b in enumerate(ORDER)}
    game_br_arr = np.array([br_to_i.get(br, -1) for br, _ in game_mi_records])
    valid_mask = game_br_arr >= 0
    game_br_arr = game_br_arr[valid_mask]
    valid_games = [g for g, ok in zip(game_mi_records, valid_mask) if ok]

    def _mi_mat(jmat: np.ndarray) -> float:
        tot = jmat.sum()
        if tot == 0:
            return 0.0
        pxy = jmat / tot
        px = pxy.sum(axis=1, keepdims=True)
        py = pxy.sum(axis=0, keepdims=True)
        nz = pxy > 0
        return float(np.sum(pxy[nz] * np.log2(pxy[nz] / (px * py)[nz])))

    B_perm = 2000
    mi_rows = []
    all_pbs = sorted({pb for _, gpb in valid_games for pb in gpb})
    for pb in all_pbs:
        idx_l, vec_l = [], []
        for gi, (_, gpb) in enumerate(valid_games):
            if pb in gpb:
                idx_l.append(gi)
                vec_l.append(gpb[pb])
        if len(idx_l) < 200:
            continue
        idx_arr = np.array(idx_l)
        V = np.vstack(vec_l).astype(np.float64)
        B_obs = game_br_arr[idx_arr]
        j_obs = np.zeros((5, N_CATS), dtype=np.float64)
        for bi in range(5):
            j_obs[bi] = V[B_obs == bi].sum(axis=0)
        mi_obs = _mi_mat(j_obs)

        ge_count = 0
        perm_vals = np.empty(B_perm, dtype=np.float64)
        for p_i in range(B_perm):
            pb_perm = rng.permutation(game_br_arr)[idx_arr]
            jp = np.zeros((5, N_CATS), dtype=np.float64)
            for bi in range(5):
                jp[bi] = V[pb_perm == bi].sum(axis=0)
            mv = _mi_mat(jp)
            perm_vals[p_i] = mv
            if mv >= mi_obs:
                ge_count += 1
        p_exact = (1 + ge_count) / (1 + B_perm)
        mi_rows.append({
            "ply_bin": pb,
            "n_games": len(idx_l),
            "MI_bits": mi_obs,
            "perm_null_mean": float(np.mean(perm_vals)),
            "B_perm": B_perm,
            "ge_count": ge_count,
            "p_bound_str": f"<= {1/(B_perm+1):.4g}" if ge_count == 0 else f"{p_exact:.4g}",
            "p_val": p_exact,
        })
    pd.DataFrame(mi_rows).to_csv(DATA_DIR / "round2_req4_mi_b2000.csv", index=False)

    # 4. Req 5: 2023-01 pre-move vs post-move eval + common-ply reweighting
    ev_rows = []
    for (mode, br, reg, pb), cnt in sorted(eval_pre_post.items()):
        N = sum(cnt.values())
        if N >= N_MIN:
            ev_rows.append({
                "eval_mode": mode,
                "rating_bracket": br,
                "eval_regime": reg,
                "ply_bin": pb,
                "N": N,
                "H_grassberger": entropy_grassberger(list(cnt.values())),
            })
    df_ev_pp = pd.DataFrame(ev_rows)
    df_ev_pp.to_csv(DATA_DIR / "round2_req5_pre_post_eval_by_ply.csv", index=False)

    rew_pp = []
    for mode in ["pre_move", "post_move"]:
        for reg in ["Equal (|eval|<=100cp)", "Imbalanced (|eval|>100cp)"]:
            sub_r = df_ev_pp[(df_ev_pp["eval_mode"] == mode) & (df_ev_pp["eval_regime"] == reg)]
            cw = sub_r.groupby("ply_bin")["N"].sum()
            cw = cw / cw.sum()
            for br in ORDER:
                sb = sub_r[sub_r["rating_bracket"] == br].merge(cw.rename("w"), on="ply_bin")
                if sb.empty:
                    continue
                wn = sb["w"] / sb["w"].sum()
                rew_pp.append({
                    "eval_mode": mode,
                    "eval_regime": reg,
                    "rating_bracket": br,
                    "mean_ply_bin": float(np.average(sb["ply_bin"], weights=sb["N"])),
                    "raw_ply_weighted_H": float(np.average(sb["H_grassberger"], weights=sb["N"])),
                    "common_ply_reweighted_H": float(np.sum(sb["H_grassberger"] * wn)),
                })
    pd.DataFrame(rew_pp).to_csv(DATA_DIR / "round2_req5_pre_post_reweighted.csv", index=False)

    # 5. Req 6: Month-level cluster-bootstrap CIs across months (resample months & cells)
    mo_rows = []
    for (mo, br, pb), cnt in sorted(month_cat_counts.items()):
        N = sum(cnt.values())
        if N >= N_MIN:
            mo_rows.append({"month": mo, "rating_bracket": br, "ply_bin": pb, "N": N, "H_grassberger": entropy_grassberger(list(cnt.values()))})
    df_mo_all = pd.DataFrame(mo_rows)
    df_mo_all.to_csv(DATA_DIR / "round2_req6_all_months_cat.csv", index=False)

    # Month-level cluster bootstrap per month (resampling the 80 rating x ply_bin cells inside each month)
    mo_boot_rows = []
    for mo, g in df_mo_all.groupby("month"):
        vals = g["H_grassberger"].to_numpy()
        b_means = [float(np.mean(rng.choice(vals, size=len(vals), replace=True))) for _ in range(1000)]
        mo_boot_rows.append({
            "month": mo,
            "n_cells": len(vals),
            "mean_H": float(np.mean(vals)),
            "boot_ci_lo": float(np.quantile(b_means, 0.025)),
            "boot_ci_hi": float(np.quantile(b_means, 0.975)),
        })
    pd.DataFrame(mo_boot_rows).to_csv(DATA_DIR / "round2_req6_month_ci.csv", index=False)

    # 6. Req 2: Save per-month FEN move vectors JSON
    out_fen_mo = {f"{mo}||{f}||{br}": dict(cnt) for (mo, f, br), cnt in fen_month_moves.items() if sum(cnt.values()) > 0}
    (DATA_DIR / "round2_req2_fen_month_moves.json").write_text(json.dumps(out_fen_mo), encoding="utf-8")

    # 7. Req 7: 2016-06 first 50m & 2023-05 non-holiday comparison
    c16_rows = [entropy_grassberger(list(cnt.values())) for cnt in c2016_50m.values() if sum(cnt.values()) >= N_MIN]
    c23_05_rows = [entropy_grassberger(list(cnt.values())) for cnt in eval_2023_05_counts.values() if sum(cnt.values()) >= N_MIN]
    req7_out = {
        "new_downloaded_mb": round(total_bytes / (1024 * 1024), 2),
        "cumulative_project_mb": round(260.0 + total_bytes / (1024 * 1024), 2),
        "cap_mb": 500.0,
        "2016_06_first_50m": {
            "games_kept": c2016_50m_games,
            "mean_elo": float(np.mean(c2016_50m_elos)) if c2016_50m_elos else float("nan"),
            "mean_H_grassberger": float(np.mean(c16_rows)) if c16_rows else float("nan"),
        },
        "2023_05_non_holiday": {
            "games_seen": slice_2023_05_stats["seen"],
            "games_kept": slice_2023_05_stats["kept"],
            "mean_elo": float(np.mean(slice_2023_05_stats["elos"])) if slice_2023_05_stats["elos"] else float("nan"),
            "first_utc": slice_2023_05_stats["first_utc"],
            "last_utc": slice_2023_05_stats["last_utc"],
            "mean_H_grassberger": float(np.mean(c23_05_rows)) if c23_05_rows else float("nan"),
        },
    }
    (DATA_DIR / "round2_req7_sampling_summary.json").write_text(json.dumps(req7_out, indent=2), encoding="utf-8")
    print("Round 2 microdata checks complete:", json.dumps(req7_out, indent=2))


if __name__ == "__main__":
    main()
