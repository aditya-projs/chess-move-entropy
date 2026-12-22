"""Stockfish evaluation analysis and out-of-archive independent verification.

1. Queries Lichess Stockfish Cloud Eval API (multiPv=5) on recurring exact-FEN
   positions present across all 5 rating brackets (N >= 50 per bracket) in
   Data/stage_d_fen_entropy.csv, normalizing centipawns to the side to move.
2. Streams an independent 6th validation month (2023-01, 20.0 MB compressed;
   cumulative project download = 120.0 MB < 500 MB) to:
   (a) check out-of-sample cross-month category entropy consistency beyond the
       5 primary archives, and
   (b) parse embedded Stockfish [%eval ...] PGN annotations from computer-analyzed
       Lichess games to measure entropy across Stockfish evaluation regimes
       (|eval| <= 1.0 pawns vs. |eval| > 1.0 pawns) and rating brackets.
"""

from __future__ import annotations

import io
import json
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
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

from entropy_estimators import estimate_all
from stream_lichess_entropy import (
    N_MIN,
    classify_time_control,
    move_category,
    parse_clock_seconds,
    rating_bracket,
    stream_month_chunk,
)

DATA_DIR = ROOT / "Data"
EVAL_RE = re.compile(r"\[%eval\s+(#-?\d+|-?\d+(?:\.\d+)?)\]")
INDEP_MONTH = ("2023-01", "https://database.lichess.org/standard/lichess_db_standard_rated_2023-01.pgn.zst", 20 * 1024 * 1024)


def _ssl_ctx() -> ssl.SSLContext:
    for p in ("/etc/ssl/cert.pem", "/opt/homebrew/etc/openssl@3/cert.pem"):
        if Path(p).exists():
            return ssl.create_default_context(cafile=p)
    return ssl.create_default_context()


def eval_to_cp_white(token: str) -> float:
    """Convert PGN [%eval ...] token (pawns or #mate) to centipawns (White POV)."""
    if token.startswith("#"):
        sign = -1.0 if token.startswith("#-") else 1.0
        return sign * 1000.0
    return float(token) * 100.0


def pv_score_cp(pv: dict, white_to_move: bool) -> float | None:
    """Convert Lichess Cloud Eval PV score to side-to-move centipawns."""
    if "cp" in pv and pv["cp"] is not None:
        cp_w = float(pv["cp"])
    elif "mate" in pv and pv["mate"] is not None:
        m = int(pv["mate"])
        cp_w = 1000.0 if m > 0 else -1000.0
    else:
        return None
    return cp_w if white_to_move else -cp_w


def fetch_cloud_eval(fen4: str, ctx: ssl.SSLContext) -> dict | None:
    fen6 = f"{fen4} 0 1"
    url = f"https://lichess.org/api/cloud-eval?multiPv=5&fen={urllib.parse.quote(fen6)}"
    req = urllib.request.Request(url, headers={"User-Agent": "ChessEntropyResearch/1.0 (academic)"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=15, context=ctx) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(0.5)
    return None


def run_cloud_eval_analysis(ctx: ssl.SSLContext) -> dict:
    df_fen = pd.read_csv(DATA_DIR / "stage_d_fen_entropy.csv")
    agg = (
        df_fen.groupby("fen4", as_index=False)
        .agg(n_brackets=("rating_bracket", "nunique"), total_N=("N", "sum"), ply=("ply", "first"))
    )
    target_fens = agg[agg["n_brackets"] == 5].sort_values("total_N", ascending=False)["fen4"].tolist()

    sf_rows: List[dict] = []
    for idx, fen4 in enumerate(target_fens):
        data = fetch_cloud_eval(fen4, ctx)
        if data and data.get("pvs"):
            white_to_move = fen4.split(" ")[1] == "w"
            pvs = data["pvs"]
            cps = [pv_score_cp(pv, white_to_move) for pv in pvs]
            cps = [c for c in cps if c is not None]
            if cps:
                cp1 = cps[0]
                cp2 = cps[1] if len(cps) >= 2 else float("nan")
                cp3 = cps[2] if len(cps) >= 3 else float("nan")
                delta_12 = (cp1 - cp2) if not np.isnan(cp2) else float("nan")
                delta_13 = (cp1 - cp3) if not np.isnan(cp3) else float("nan")
                sf_rows.append({
                    "fen4": fen4,
                    "sf_depth": int(data.get("depth", 0)),
                    "sf_n_pvs": len(cps),
                    "sf_best_move": pvs[0].get("moves", "").split(" ")[0],
                    "sf_cp1": cp1,
                    "sf_cp2": cp2,
                    "sf_delta_12": delta_12,
                    "sf_delta_13": delta_13,
                })
        time.sleep(0.10)

    df_sf = pd.DataFrame(sf_rows)
    df_sf.to_csv(DATA_DIR / "stage_e_stockfish_cloud_eval.csv", index=False)

    merged = df_fen.merge(df_sf, on="fen4", how="inner")
    merged.to_csv(DATA_DIR / "stage_e_fen_stockfish_merged.csv", index=False)

    valid_delta = merged.dropna(subset=["sf_delta_12"]).copy()
    valid_delta["regime"] = np.where(valid_delta["sf_delta_12"] >= 30.0, "Forced (delta_12 >= 30 cp)", "Flexible (delta_12 < 30 cp)")

    regime_table = (
        valid_delta.groupby(["rating_bracket", "regime"], as_index=False)
        .agg(
            n_fens=("fen4", "count"),
            mean_H_norm=("H_norm_grassberger", "mean"),
            mean_H_gb=("H_grassberger", "mean"),
            mean_delta_12=("sf_delta_12", "mean"),
        )
    )
    regime_table.to_csv(DATA_DIR / "stage_e_stockfish_regime_by_rating.csv", index=False)

    corr_rows = []
    for br, sub in valid_delta.groupby("rating_bracket"):
        if len(sub) >= 10:
            r_sp, p_sp = stats.spearmanr(sub["sf_delta_12"], sub["H_norm_grassberger"])
            r_pe, p_pe = stats.pearsonr(sub["sf_delta_12"], sub["H_norm_grassberger"])
            corr_rows.append({
                "rating_bracket": br,
                "n_fens": int(len(sub)),
                "spearman_r": float(r_sp),
                "spearman_p": float(p_sp),
                "pearson_r": float(r_pe),
                "pearson_p": float(p_pe),
            })

    overall_sp = stats.spearmanr(valid_delta["sf_delta_12"], valid_delta["H_norm_grassberger"]) if len(valid_delta) >= 10 else (float("nan"), float("nan"))
    return {
        "target_all5_fens": len(target_fens),
        "cloud_eval_hits": len(df_sf),
        "merged_fen_bracket_rows": len(merged),
        "mean_sf_depth": float(df_sf["sf_depth"].mean()) if not df_sf.empty else float("nan"),
        "overall_spearman_delta12_vs_Hnorm": {"r": float(overall_sp[0]), "p": float(overall_sp[1])},
        "correlations_by_rating": corr_rows,
        "regime_by_rating": regime_table.to_dict(orient="records"),
    }


def run_independent_month_and_pgn_eval() -> dict:
    month, url, budget = INDEP_MONTH
    raw_zst, dl_bytes = stream_month_chunk(url, budget)
    dctx = zstd.ZstdDecompressor()
    reader = dctx.stream_reader(io.BytesIO(raw_zst))
    text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")

    games_seen = 0
    games_kept = 0
    games_with_eval = 0
    plies_kept = 0
    plies_with_eval = 0

    cat_by_ply: Dict[Tuple[str, int], Counter] = defaultdict(Counter)
    eval_regime_counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    cpl_by_bracket: Dict[str, List[float]] = defaultdict(list)

    while True:
        try:
            game = chess.pgn.read_game(text_stream)
        except Exception:
            break
        if game is None:
            break
        games_seen += 1
        headers = game.headers
        tc_type = classify_time_control(headers.get("Event", ""))
        if tc_type is None:
            continue
        try:
            w_elo = int(headers.get("WhiteElo", "0"))
            b_elo = int(headers.get("BlackElo", "0"))
        except ValueError:
            continue
        if w_elo <= 0 or b_elo <= 0:
            continue

        games_kept += 1
        board = game.board()
        node = game
        ply = 0
        prev_cp_white: float | None = 19.0  # starting position Stockfish baseline (~+0.19)
        saw_eval_in_game = False

        while node.variations:
            next_node = node.variations[0]
            move = next_node.move
            ply += 1
            if ply > 80:
                break

            turn_is_white = board.turn
            elo = w_elo if turn_is_white else b_elo
            bracket = rating_bracket(elo)
            comment = next_node.comment or ""

            clk = parse_clock_seconds(comment)
            if clk is not None and clk < 30.0:
                board.push(move)
                node = next_node
                m_ev = EVAL_RE.search(comment)
                if m_ev:
                    prev_cp_white = eval_to_cp_white(m_ev.group(1))
                continue

            cat = move_category(board, move)
            ply_bin = ((ply - 1) // 5) * 5 + 1
            cat_by_ply[(bracket, ply_bin)][cat] += 1
            plies_kept += 1

            m_ev = EVAL_RE.search(comment)
            if m_ev:
                saw_eval_in_game = True
                plies_with_eval += 1
                curr_cp_white = eval_to_cp_white(m_ev.group(1))
                if prev_cp_white is not None:
                    # Centipawn loss from mover's perspective (>= 0)
                    loss = (prev_cp_white - curr_cp_white) if turn_is_white else (curr_cp_white - prev_cp_white)
                    cpl_by_bracket[bracket].append(float(max(0.0, min(loss, 1000.0))))
                    regime = "Equal (|eval|<=100cp)" if abs(prev_cp_white) <= 100.0 else "Imbalanced (|eval|>100cp)"
                    eval_regime_counts[(bracket, regime)][cat] += 1
                prev_cp_white = curr_cp_white
            else:
                prev_cp_white = None

            board.push(move)
            node = next_node

        if saw_eval_in_game:
            games_with_eval += 1

    indep_rows = []
    for (br, pb), cnt in sorted(cat_by_ply.items()):
        N = sum(cnt.values())
        if N < N_MIN:
            continue
        est = estimate_all(list(cnt.values()))
        indep_rows.append({
            "month": month,
            "rating_bracket": br,
            "ply_bin": pb,
            "N": int(N),
            "H_mle": est["mle"],
            "H_grassberger": est["grassberger"],
            "H_chao_shen": est["chao_shen"],
        })
    df_indep = pd.DataFrame(indep_rows)
    df_indep.to_csv(DATA_DIR / "stage_e_independent_2023_01.csv", index=False)

    ev_rows = []
    for (br, reg), cnt in sorted(eval_regime_counts.items()):
        N = sum(cnt.values())
        if N < N_MIN:
            continue
        est = estimate_all(list(cnt.values()))
        ev_rows.append({
            "rating_bracket": br,
            "eval_regime": reg,
            "N": int(N),
            "H_grassberger": est["grassberger"],
            "H_mle": est["mle"],
        })
    df_ev = pd.DataFrame(ev_rows)
    df_ev.to_csv(DATA_DIR / "stage_e_pgn_eval_regimes.csv", index=False)

    cpl_rows = []
    for br in sorted(cpl_by_bracket.keys()):
        arr = np.array(cpl_by_bracket[br], dtype=np.float64)
        if len(arr) >= N_MIN:
            cpl_rows.append({
                "rating_bracket": br,
                "n_eval_plies": int(len(arr)),
                "mean_cpl": float(np.mean(arr)),
                "median_cpl": float(np.median(arr)),
                "blunder_rate_ge_100cp": float(np.mean(arr >= 100.0)),
            })
    pd.DataFrame(cpl_rows).to_csv(DATA_DIR / "stage_e_pgn_cpl_by_rating.csv", index=False)

    return {
        "month": month,
        "downloaded_bytes": int(dl_bytes),
        "downloaded_mb": round(dl_bytes / (1024 * 1024), 2),
        "games_seen": games_seen,
        "games_kept": games_kept,
        "games_with_embedded_stockfish_eval": games_with_eval,
        "plies_kept": plies_kept,
        "plies_with_embedded_stockfish_eval": plies_with_eval,
        "mean_H_grassberger_2023_01": float(df_indep["H_grassberger"].mean()) if not df_indep.empty else float("nan"),
        "eval_regime_entropy": ev_rows,
        "cpl_by_rating": cpl_rows,
    }


def main() -> None:
    ctx = _ssl_ctx()
    print("Running Stockfish Cloud Eval analysis on recurring all-5-bracket FENs...")
    sf_cloud = run_cloud_eval_analysis(ctx)
    print("Running independent 6th-month (2023-01) stream & embedded PGN [%eval] analysis...")
    indep = run_independent_month_and_pgn_eval()

    # Verify cumulative total downloaded across Stage D (100 MB) + independent check (20 MB) < 500 MB
    stage_d_sum = json.loads((DATA_DIR / "stage_d_summary.json").read_text(encoding="utf-8"))
    total_all_bytes = int(stage_d_sum["total_downloaded_bytes"]) + int(indep["downloaded_bytes"])
    assert total_all_bytes < 500 * 1024 * 1024, f"Exceeded 500 MB cumulative cap: {total_all_bytes}"

    out = {
        "cumulative_downloaded_bytes_all_stages": total_all_bytes,
        "cumulative_downloaded_mb_all_stages": round(total_all_bytes / (1024 * 1024), 2),
        "stockfish_cloud_eval": sf_cloud,
        "independent_archive_and_pgn_eval": indep,
    }
    (DATA_DIR / "stage_e_stockfish_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
