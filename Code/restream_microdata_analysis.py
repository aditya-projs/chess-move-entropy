"""Re-stream bounded Lichess chunks (140.0 MB total; cumulative project = 260.0 MB < 500 MB)
to compute game-level and position-controlled microdata statistics required by Tasks 1-7:

- Task 1(b,c,d): Position-controlled diversity H(C | D, ply_bin, r), within/between decomposition,
                 and mutual information I(category; rating | ply_bin) with game-level permutation test.
- Task 2 & 7:    2023-01 [%eval] ply-stratified and reweighted analysis, plus explicit check/capture breakdown.
- Task 3(c):     Game-level cluster bootstrap (resampling games, not moves) for rating gradients.
- Task 4(c):     Full move-count vectors for recurring opening FENs (top human move & consensus rate).
- Task 6(a-f):   Month-by-month diagnostics (2019-03 42k check, mover vs average/opponent rating,
                 rating-pool drift, non-prefix 2023-01 slice [20-40 MB], and clock <30s audit).
"""

from __future__ import annotations

import io
import json
import math
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import chess
import chess.pgn
import numpy as np
import pandas as pd
import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "Code") not in sys.path:
    sys.path.insert(0, str(ROOT / "Code"))

from entropy_estimators import entropy_grassberger, entropy_mle, estimate_all
from stream_lichess_entropy import (
    N_MIN,
    _build_ssl_context,
    classify_time_control,
    move_category,
    parse_clock_seconds,
    rating_bracket,
)

DATA_DIR = ROOT / "Data"
EVAL_RE = re.compile(r"\[%eval\s+(#-?\d+|-?\d+(?:\.\d+)?)\]")

PRIMARY_MONTHS = [
    ("2016-06", "https://database.lichess.org/standard/lichess_db_standard_rated_2016-06.pgn.zst", 20 * 1024 * 1024),
    ("2019-03", "https://database.lichess.org/standard/lichess_db_standard_rated_2019-03.pgn.zst", 20 * 1024 * 1024),
    ("2021-09", "https://database.lichess.org/standard/lichess_db_standard_rated_2021-09.pgn.zst", 20 * 1024 * 1024),
    ("2024-05", "https://database.lichess.org/standard/lichess_db_standard_rated_2024-05.pgn.zst", 20 * 1024 * 1024),
    ("2026-10", "https://database.lichess.org/standard/lichess_db_standard_rated_2026-10.pgn.zst", 20 * 1024 * 1024),
]
URL_2023_01 = "https://database.lichess.org/standard/lichess_db_standard_rated_2023-01.pgn.zst"

# Compact category index for fast game-level cluster bootstrap & permutation tests
CAT_LIST = [
    "P_quiet", "P_capture", "P_promo",
    "N_quiet", "N_capture",
    "B_quiet", "B_capture",
    "R_quiet", "R_capture",
    "Q_quiet", "Q_capture",
    "K_quiet", "K_capture", "K_castle",
]
CAT_IDX = {c: i for i, c in enumerate(CAT_LIST)}
N_CATS = len(CAT_LIST)

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


def eval_to_cp_white(token: str) -> float:
    if token.startswith("#"):
        return -1000.0 if token.startswith("#-") else 1000.0
    return float(token) * 100.0


def coarse_position_descriptor(board: chess.Board) -> str:
    """Coarse structural position state D(S): material phase + check + castling rights."""
    mat = 0
    for sq, pc in board.piece_map().items():
        mat += PIECE_VALUES.get(pc.piece_type, 0)
    if mat >= 60:
        phase = "FullMat"
    elif mat >= 36:
        phase = "MidMat"
    elif mat >= 16:
        phase = "LateMidMat"
    else:
        phase = "EndMat"
    chk = "Chk" if board.is_check() else "NoChk"
    cas = "Cas" if board.has_castling_rights(board.turn) else "NoCas"
    return f"{phase}_{chk}_{cas}"


def download_bytes(url: str, max_bytes: int, timeout: int = 90) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ChessEntropyResearch/1.0 (academic)"})
    ctx = _build_ssl_context()
    buf = bytearray()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        while len(buf) < max_bytes:
            chunk = resp.read(min(262144, max_bytes - len(buf)))
            if not chunk:
                break
            buf.extend(chunk)
    return bytes(buf)


def iter_games_from_zst_slices(raw_bytes: bytes, split_at: int | None = None):
    """Yield (slice_tag, chess.pgn.Game) from raw compressed bytes.
    Tracks bio.tell() so bytes <= split_at are tagged 'prefix' and > split_at 'nonprefix'.
    """
    bio = io.BytesIO(raw_bytes)
    dctx = zstd.ZstdDecompressor()
    reader = dctx.stream_reader(bio)
    text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")

    while True:
        slice_tag = "prefix" if (split_at is None or bio.tell() <= split_at) else "nonprefix"
        try:
            g = chess.pgn.read_game(text_stream)
        except Exception:
            break
        if g is None:
            break
        yield slice_tag, g


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261223)

    total_new_bytes = 0
    month_diag_rows: List[dict] = []

    # Task 1: (ply_bin, bracket) -> desc -> Counter(cat) & (ply_bin, bracket) -> Counter(cat)
    desc_counts: Dict[Tuple[int, str], Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    pooled_counts: Dict[Tuple[int, str], Counter] = defaultdict(Counter)

    # Task 6b & 6c: per-month rating & assignment comparisons
    month_br_counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    assign_counts: Dict[Tuple[str, str, int], Counter] = defaultdict(Counter)  # (scheme, bracket, ply_bin)

    # Task 6f: clock filter audit by (time_control, ply_bin)
    clock_audit: Dict[Tuple[str, int], List[int]] = defaultdict(lambda: [0, 0])  # [kept, skipped_lt30]

    # Task 3c & 1d: per-game player-side vectors keyed by game so game-level bootstrap resamples whole games
    # Store list of (w_br, b_br, w_early_vec, b_early_vec, w_late_vec, b_late_vec)
    game_records_boot: List[Tuple[str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    game_mi_records: List[Tuple[str, Dict[int, np.ndarray]]] = []

    # Task 4c & 5b: recurring FEN full move-count vectors (for FENs up to ply 12)
    fen_move_vecs: Dict[Tuple[str, str], Counter] = defaultdict(Counter)  # (fen4, bracket) -> Counter(uci)

    # Stream 5 primary months (20 MB each = 100 MB)
    for month, url, budget in PRIMARY_MONTHS:
        raw = download_bytes(url, budget)
        total_new_bytes += len(raw)

        m_seen = 0
        m_kept = 0
        m_bullet = 0
        m_other_skip = 0
        elos_seen: List[int] = []
        first_utc, last_utc = None, None

        for _, game in iter_games_from_zst_slices(raw, split_at=None):
            m_seen += 1
            hdr = game.headers
            ev = hdr.get("Event", "")
            ev_low = ev.lower()
            tc = classify_time_control(ev)
            if tc is None:
                if "bullet" in ev_low:
                    m_bullet += 1
                else:
                    m_other_skip += 1
                continue
            try:
                w_elo = int(hdr.get("WhiteElo", "0"))
                b_elo = int(hdr.get("BlackElo", "0"))
            except ValueError:
                m_other_skip += 1
                continue
            if w_elo <= 0 or b_elo <= 0:
                m_other_skip += 1
                continue

            m_kept += 1
            elos_seen.extend([w_elo, b_elo])
            utc_dt = f"{hdr.get('UTCDate','')} {hdr.get('UTCTime','')}"
            if first_utc is None:
                first_utc = utc_dt
            last_utc = utc_dt

            matched = abs(w_elo - b_elo) <= 100
            avg_br = rating_bracket((w_elo + b_elo) // 2)

            board = game.board()
            node = game
            ply = 0

            w_early = np.zeros(N_CATS, dtype=np.int16)
            b_early = np.zeros(N_CATS, dtype=np.int16)
            w_late = np.zeros(N_CATS, dtype=np.int16)
            b_late = np.zeros(N_CATS, dtype=np.int16)
            game_pb_vecs: Dict[int, np.ndarray] = {}
            w_br = rating_bracket(w_elo)
            b_br = rating_bracket(b_elo)

            while node.variations:
                nxt = node.variations[0]
                move = nxt.move
                ply += 1
                if ply > 80:
                    break

                turn_w = board.turn
                elo = w_elo if turn_w else b_elo
                opp_elo = b_elo if turn_w else w_elo
                br = rating_bracket(elo)
                opp_br = rating_bracket(opp_elo)
                ply_bin = ((ply - 1) // 5) * 5 + 1

                cat = move_category(board, move)
                c_idx = CAT_IDX.get(cat, -1)

                clk = parse_clock_seconds(nxt.comment or "")
                if clk is not None and clk < 30.0:
                    clock_audit[(tc, ply_bin)][1] += 1
                    assign_counts[("noclk_mover", br, ply_bin)][cat] += 1
                    board.push(move)
                    node = nxt
                    continue
                clock_audit[(tc, ply_bin)][0] += 1
                assign_counts[("noclk_mover", br, ply_bin)][cat] += 1

                # Task 1: coarse position descriptor
                desc = coarse_position_descriptor(board)
                desc_counts[(ply_bin, br)][desc][cat] += 1
                pooled_counts[(ply_bin, br)][cat] += 1

                # Task 6b & 6c
                if ply_bin <= 21:
                    month_br_counts[(month, br)][cat] += 1
                assign_counts[("mover", br, ply_bin)][cat] += 1
                assign_counts[("opponent", opp_br, ply_bin)][cat] += 1
                assign_counts[("average", avg_br, ply_bin)][cat] += 1
                if matched:
                    assign_counts[("matched_diff100", br, ply_bin)][cat] += 1

                # Task 3c & 1d per-game vectors
                if c_idx >= 0:
                    if ply <= 25:
                        if turn_w:
                            w_early[c_idx] += 1
                        else:
                            b_early[c_idx] += 1
                    elif ply >= 51:
                        if turn_w:
                            w_late[c_idx] += 1
                        else:
                            b_late[c_idx] += 1
                    if ply_bin not in game_pb_vecs:
                        game_pb_vecs[ply_bin] = np.zeros(N_CATS, dtype=np.int16)
                    game_pb_vecs[ply_bin][c_idx] += 1

                # Task 4c & 5b: FEN move vectors (plies 1..9 covering all 155 target FENs + popular openings)
                if ply <= 9:
                    fen4 = " ".join(board.fen().split(" ")[:4])
                    fen_move_vecs[(fen4, br)][move.uci()] += 1

                board.push(move)
                node = nxt

            game_records_boot.append((w_br, b_br, w_early, b_early, w_late, b_late))
            if game_pb_vecs and len(game_mi_records) < 40000:
                game_mi_records.append((avg_br, game_pb_vecs))

        month_diag_rows.append({
            "month": month,
            "downloaded_mb": round(len(raw) / (1024 * 1024), 2),
            "games_seen": m_seen,
            "games_kept": m_kept,
            "games_skipped_bullet": m_bullet,
            "games_skipped_other": m_other_skip,
            "mean_elo": float(np.mean(elos_seen)) if elos_seen else float("nan"),
            "median_elo": float(np.median(elos_seen)) if elos_seen else float("nan"),
            "first_utc": first_utc,
            "last_utc": last_utc,
        })
        print(f"[{month}] seen={m_seen}, kept={m_kept}, mean_elo={np.mean(elos_seen):.1f}, span={first_utc} -> {last_utc}")

    # Stream 40 MB of 2023-01 split into 0-20 MB prefix and 20-40 MB nonprefix
    raw_2023 = download_bytes(URL_2023_01, 40 * 1024 * 1024)
    total_new_bytes += len(raw_2023)
    split_bytes = 20 * 1024 * 1024

    slice_stats = defaultdict(lambda: {"seen": 0, "kept": 0, "elos": [], "first_utc": None, "last_utc": None})
    slice_counts: Dict[Tuple[str, str, int], Counter] = defaultdict(Counter)
    # Task 2 & 7: 2023-01 [%eval] breakdown by (bracket, regime, ply_bin)
    eval_ply_counts: Dict[Tuple[str, str, int], Counter] = defaultdict(Counter)
    eval_check_counts: Dict[Tuple[str, str, int], List[int]] = defaultdict(lambda: [0, 0, 0])  # [total, checks, captures]

    for stag, game in iter_games_from_zst_slices(raw_2023, split_at=split_bytes):
        slice_stats[stag]["seen"] += 1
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
        slice_stats[stag]["kept"] += 1
        slice_stats[stag]["elos"].extend([w_elo, b_elo])
        utc_dt = f"{hdr.get('UTCDate','')} {hdr.get('UTCTime','')}"
        if slice_stats[stag]["first_utc"] is None:
            slice_stats[stag]["first_utc"] = utc_dt
        slice_stats[stag]["last_utc"] = utc_dt

        board = game.board()
        node = game
        ply = 0
        prev_cp: float | None = 19.0
        while node.variations:
            nxt = node.variations[0]
            move = nxt.move
            ply += 1
            if ply > 80:
                break
            br = rating_bracket(w_elo if board.turn else b_elo)
            ply_bin = ((ply - 1) // 5) * 5 + 1
            comment = nxt.comment or ""
            clk = parse_clock_seconds(comment)
            m_ev = EVAL_RE.search(comment)
            if clk is not None and clk < 30.0:
                board.push(move)
                node = nxt
                if m_ev:
                    prev_cp = eval_to_cp_white(m_ev.group(1))
                continue

            cat = move_category(board, move)
            slice_counts[(stag, br, ply_bin)][cat] += 1
            if ply_bin <= 21:
                month_br_counts[(f"2023-01-{stag}", br)][cat] += 1

            if m_ev:
                curr_cp = eval_to_cp_white(m_ev.group(1))
                if prev_cp is not None:
                    regime = "Equal (|eval|<=100cp)" if abs(prev_cp) <= 100.0 else "Imbalanced (|eval|>100cp)"
                    eval_ply_counts[(br, regime, ply_bin)][cat] += 1
                    is_cap = int(board.is_capture(move))
                    is_chk = int(board.gives_check(move))
                    eval_check_counts[(br, regime, ply_bin)][0] += 1
                    eval_check_counts[(br, regime, ply_bin)][1] += is_chk
                    eval_check_counts[(br, regime, ply_bin)][2] += is_cap
                prev_cp = curr_cp
            else:
                prev_cp = None

            board.push(move)
            node = nxt

    assert total_new_bytes < 500 * 1024 * 1024
    print(f"Total new stream downloaded: {total_new_bytes/(1024*1024):.2f} MB (cumulative with prior 120 MB = {120.0 + total_new_bytes/(1024*1024):.2f} MB < 500 MB)")

    # --- Save Task 1(b, c) Decomposition: H_pooled = H_within + H_between ---
    decomp_rows = []
    for (pb, br), pcnt in sorted(pooled_counts.items()):
        N_tot = sum(pcnt.values())
        if N_tot < N_MIN:
            continue
        h_pool = entropy_grassberger(list(pcnt.values()))
        # Conditional entropy H(C | D, pb, br) across coarse position descriptors
        h_within = 0.0
        for d_name, dcnt in desc_counts[(pb, br)].items():
            nd = sum(dcnt.values())
            if nd >= 10:
                h_within += (nd / N_tot) * entropy_grassberger(list(dcnt.values()))
            else:
                h_within += (nd / N_tot) * entropy_mle(list(dcnt.values()))
        h_between = max(0.0, h_pool - h_within)
        decomp_rows.append({
            "ply_bin": pb,
            "rating_bracket": br,
            "N": N_tot,
            "H_pooled": h_pool,
            "H_within_pos": h_within,
            "H_between_pos": h_between,
            "within_share": h_within / h_pool if h_pool > 0 else float("nan"),
        })
    pd.DataFrame(decomp_rows).to_csv(DATA_DIR / "task1_entropy_decomposition.csv", index=False)

    # --- Save Task 1(d): Mutual Information I(C; R | ply_bin) + Game-level permutation test ---
    mi_rows = []
    brackets_order = ["<1200", "1200-1499", "1500-1799", "1800-2099", "2100+"]
    br_to_i = {b: i for i, b in enumerate(brackets_order)}
    all_pbs = sorted({pb for _, gpb in game_mi_records for pb in gpb})

    game_br_arr = np.array([br_to_i.get(br, -1) for br, _ in game_mi_records])
    valid_mask = game_br_arr >= 0
    game_br_arr = game_br_arr[valid_mask]
    valid_games = [g for g, ok in zip(game_mi_records, valid_mask) if ok]

    def _compute_mi(joint_mat: np.ndarray) -> float:
        tot = joint_mat.sum()
        if tot == 0:
            return 0.0
        pxy = joint_mat / tot
        px = pxy.sum(axis=1, keepdims=True)
        py = pxy.sum(axis=0, keepdims=True)
        nz = pxy > 0
        return float(np.sum(pxy[nz] * np.log2(pxy[nz] / (px * py)[nz])))

    n_perm = 200
    for pb in all_pbs:
        # Build per-game matrix for this ply_bin
        idx_list = []
        vec_list = []
        for gi, (_, gpb) in enumerate(valid_games):
            if pb in gpb:
                idx_list.append(gi)
                vec_list.append(gpb[pb])
        if len(idx_list) < 200:
            continue
        idx_arr = np.array(idx_list)
        V = np.vstack(vec_list).astype(np.float64)  # (G_pb, 14)
        B_obs = game_br_arr[idx_arr]
        joint_obs = np.zeros((5, N_CATS), dtype=np.float64)
        for bi in range(5):
            mask = B_obs == bi
            if np.any(mask):
                joint_obs[bi] = V[mask].sum(axis=0)
        mi_obs = _compute_mi(joint_obs)

        perm_mis = np.empty(n_perm, dtype=np.float64)
        for p_i in range(n_perm):
            perm_br = rng.permutation(game_br_arr)[idx_arr]
            j_perm = np.zeros((5, N_CATS), dtype=np.float64)
            for bi in range(5):
                mask = perm_br == bi
                if np.any(mask):
                    j_perm[bi] = V[mask].sum(axis=0)
            perm_mis[p_i] = _compute_mi(j_perm)
        p_val = float((1 + np.sum(perm_mis >= mi_obs)) / (1 + n_perm))
        mi_rows.append({
            "ply_bin": pb,
            "n_games": len(idx_list),
            "n_plies": int(V.sum()),
            "MI_bits": mi_obs,
            "perm_null_mean": float(np.mean(perm_mis)),
            "perm_null_max": float(np.max(perm_mis)),
            "perm_p": p_val,
        })
    pd.DataFrame(mi_rows).to_csv(DATA_DIR / "task1_mutual_info_by_ply.csv", index=False)

    # --- Save Task 3(c): Game-level cluster bootstrap for Early (1-25) & Late (51-80) ---
    # Resample whole games, keeping White and Black mover ratings strictly separate
    boot_rows = []
    n_games_all = len(game_records_boot)
    w_br_arr = np.array([br_to_i.get(r[0], -1) for r in game_records_boot])
    b_br_arr = np.array([br_to_i.get(r[1], -1) for r in game_records_boot])
    W_early_all = np.vstack([r[2] for r in game_records_boot]).astype(np.int64)
    B_early_all = np.vstack([r[3] for r in game_records_boot]).astype(np.int64)
    W_late_all = np.vstack([r[4] for r in game_records_boot]).astype(np.int64)
    B_late_all = np.vstack([r[5] for r in game_records_boot]).astype(np.int64)

    n_boot_games = 300
    for phase_name, W_mat, B_mat in [("Early (1-25)", W_early_all, B_early_all), ("Late (51-80)", W_late_all, B_late_all)]:
        obs_counts = np.zeros((5, N_CATS), dtype=np.int64)
        obs_games = np.zeros(5, dtype=np.int64)
        for bi in range(5):
            mw = w_br_arr == bi
            mb = b_br_arr == bi
            obs_counts[bi] = W_mat[mw].sum(axis=0) + B_mat[mb].sum(axis=0)
            obs_games[bi] = int(np.sum(mw & (W_mat.sum(axis=1) > 0)) + np.sum(mb & (B_mat.sum(axis=1) > 0)))
        pts = [entropy_grassberger(obs_counts[bi]) for bi in range(5)]

        boot_mat = np.empty((n_boot_games, 5), dtype=np.float64)
        for rep in range(n_boot_games):
            picks = rng.integers(0, n_games_all, size=n_games_all)
            wb = w_br_arr[picks]
            bb = b_br_arr[picks]
            Wp = W_mat[picks]
            Bp = B_mat[picks]
            for bi in range(5):
                cnt = Wp[wb == bi].sum(axis=0) + Bp[bb == bi].sum(axis=0)
                boot_mat[rep, bi] = entropy_grassberger(cnt)

        for bi, br in enumerate(brackets_order):
            boot_rows.append({
                "phase": phase_name,
                "rating_bracket": br,
                "n_player_games": int(obs_games[bi]),
                "n_plies": int(obs_counts[bi].sum()),
                "H_grassberger": pts[bi],
                "cluster_sd": float(np.std(boot_mat[:, bi], ddof=1)),
                "cluster_ci_lo": float(np.quantile(boot_mat[:, bi], 0.025)),
                "cluster_ci_hi": float(np.quantile(boot_mat[:, bi], 0.975)),
            })
    pd.DataFrame(boot_rows).to_csv(DATA_DIR / "task3_game_cluster_bootstrap.csv", index=False)

    # --- Save Task 2 & 7: 2023-01 [%eval] ply-stratified, common-ply reweighted, & check/capture breakdown ---
    ev_ply_rows = []
    for (br, reg, pb), cnt in sorted(eval_ply_counts.items()):
        N = sum(cnt.values())
        tot_e, n_chk, n_cap = eval_check_counts[(br, reg, pb)]
        if N < N_MIN:
            continue
        ev_ply_rows.append({
            "rating_bracket": br,
            "eval_regime": reg,
            "ply_bin": pb,
            "N": N,
            "H_grassberger": entropy_grassberger(list(cnt.values())),
            "capture_rate": n_cap / tot_e if tot_e else float("nan"),
            "check_rate": n_chk / tot_e if tot_e else float("nan"),
            "P_quiet_share": cnt.get("P_quiet", 0) / N,
            "Q_capture_share": cnt.get("Q_capture", 0) / N,
        })
    df_ev_ply = pd.DataFrame(ev_ply_rows)
    df_ev_ply.to_csv(DATA_DIR / "task2_2023_eval_by_ply.csv", index=False)

    # Reweight Equal & Imbalanced regimes to a common pooled ply distribution
    reweight_rows = []
    for reg in ["Equal (|eval|<=100cp)", "Imbalanced (|eval|>100cp)"]:
        sub_r = df_ev_ply[df_ev_ply["eval_regime"] == reg]
        common_ply_weights = sub_r.groupby("ply_bin")["N"].sum()
        common_ply_weights = common_ply_weights / common_ply_weights.sum()
        for br in brackets_order:
            sub_br = sub_r[sub_r["rating_bracket"] == br]
            if sub_br.empty:
                continue
            # Raw (unreweighted) pooled entropy vs ply-reweighted average across common bins
            merged_w = sub_br.merge(common_ply_weights.rename("w"), on="ply_bin")
            w_norm = merged_w["w"] / merged_w["w"].sum()
            raw_mean_ply = float(np.average(merged_w["H_grassberger"], weights=merged_w["N"]))
            rew_mean_ply = float(np.sum(merged_w["H_grassberger"] * w_norm))
            mean_ply_num = float(np.average(merged_w["ply_bin"], weights=merged_w["N"]))
            rew_cap = float(np.sum(merged_w["capture_rate"] * w_norm))
            rew_chk = float(np.sum(merged_w["check_rate"] * w_norm))
            reweight_rows.append({
                "eval_regime": reg,
                "rating_bracket": br,
                "mean_ply_bin": mean_ply_num,
                "raw_ply_weighted_H": raw_mean_ply,
                "common_ply_reweighted_H": rew_mean_ply,
                "common_ply_capture_rate": rew_cap,
                "common_ply_check_rate": rew_chk,
            })
    pd.DataFrame(reweight_rows).to_csv(DATA_DIR / "task2_eval_reweighted.csv", index=False)

    # --- Save Task 6: Month diagnostics, rating-assignment comparison, non-prefix check, clock audit ---
    pd.DataFrame(month_diag_rows).to_csv(DATA_DIR / "task6_month_diagnostics.csv", index=False)

    m_br_rows = []
    for (mo, br), cnt in sorted(month_br_counts.items()):
        N = sum(cnt.values())
        if N >= N_MIN:
            m_br_rows.append({"month": mo, "rating_bracket": br, "N": N, "H_grassberger": entropy_grassberger(list(cnt.values()))})
    pd.DataFrame(m_br_rows).to_csv(DATA_DIR / "task6_per_month_rating_gradient.csv", index=False)

    assign_rows = []
    for (scheme, br, pb), cnt in sorted(assign_counts.items()):
        N = sum(cnt.values())
        if N >= N_MIN:
            assign_rows.append({"scheme": scheme, "rating_bracket": br, "ply_bin": pb, "N": N, "H_grassberger": entropy_grassberger(list(cnt.values()))})
    pd.DataFrame(assign_rows).to_csv(DATA_DIR / "task6_rating_assignment_check.csv", index=False)

    clk_rows = []
    for (tc, pb), (kept_n, skip_n) in sorted(clock_audit.items()):
        tot = kept_n + skip_n
        clk_rows.append({"time_control": tc, "ply_bin": pb, "kept": kept_n, "skipped_lt_30s": skip_n, "skip_pct": 100.0 * skip_n / tot if tot else 0.0})
    pd.DataFrame(clk_rows).to_csv(DATA_DIR / "task6_clock_filter_audit.csv", index=False)

    # Non-prefix vs Prefix summary on 2023-01
    slice_summary = {}
    for stag in ("prefix", "nonprefix"):
        st = slice_stats[stag]
        slice_rows = [
            {"rating_bracket": br, "ply_bin": pb, "N": sum(cnt.values()), "H_grassberger": entropy_grassberger(list(cnt.values()))}
            for (s, br, pb), cnt in slice_counts.items()
            if s == stag and sum(cnt.values()) >= N_MIN
        ]
        df_sl = pd.DataFrame(slice_rows)
        slice_summary[stag] = {
            "games_seen": st["seen"],
            "games_kept": st["kept"],
            "mean_elo": float(np.mean(st["elos"])) if st["elos"] else float("nan"),
            "first_utc": st["first_utc"],
            "last_utc": st["last_utc"],
            "mean_H_grassberger": float(df_sl["H_grassberger"].mean()) if not df_sl.empty else float("nan"),
        }
    (DATA_DIR / "task6_2023_prefix_vs_nonprefix.json").write_text(json.dumps(slice_summary, indent=2), encoding="utf-8")

    # Save FEN move vectors for Task 4(c) & Task 5(b) (keep FENs with >= 50 moves in at least one bracket)
    out_fen_vecs = {
        f"{fen4}||{br}": dict(cnt)
        for (fen4, br), cnt in fen_move_vecs.items()
        if sum(cnt.values()) >= N_MIN
    }
    (DATA_DIR / "task4_fen_move_vectors.json").write_text(json.dumps(out_fen_vecs), encoding="utf-8")

    meta = {
        "new_downloaded_bytes": total_new_bytes,
        "new_downloaded_mb": round(total_new_bytes / (1024 * 1024), 2),
        "cumulative_project_mb": round(120.0 + total_new_bytes / (1024 * 1024), 2),
        "cap_mb": 500.0,
        "games_for_mi_perm": len(valid_games),
        "n_permutations": n_perm,
    }
    (DATA_DIR / "restream_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Microdata re-stream complete:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
