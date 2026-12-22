"""Stage D: Bounded multi-month Lichess PGN.zst streaming and Shannon entropy analysis.

Downloads bounded compressed byte budgets from several distinct Lichess monthly
standard-rated archives (< 500 MB cumulative across all months), decompresses on
the fly via zstandard without ever unpacking a full month to disk, filters to
rated Rapid and Blitz games, excludes plies with < 30s remaining clock, and
computes bias-corrected Shannon entropy (Grassberger primary, MLE/Miller-Madow/
Chao-Shen comparisons) while excluding under-sampled cells (N < N_min).
"""

from __future__ import annotations

import io
import json
import re
import ssl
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

from entropy_estimators import (
    bootstrap_entropy_ci,
    estimate_all,
)

DATA_DIR = ROOT / "Data"
N_MIN = 50
MAX_TOTAL_BYTES = 460 * 1024 * 1024  # Strictly < 500 MB cumulative

MONTH_TARGETS: List[Tuple[str, str, int]] = [
    ("2016-06", "https://database.lichess.org/standard/lichess_db_standard_rated_2016-06.pgn.zst", 20 * 1024 * 1024),
    ("2019-03", "https://database.lichess.org/standard/lichess_db_standard_rated_2019-03.pgn.zst", 20 * 1024 * 1024),
    ("2021-09", "https://database.lichess.org/standard/lichess_db_standard_rated_2021-09.pgn.zst", 20 * 1024 * 1024),
    ("2024-05", "https://database.lichess.org/standard/lichess_db_standard_rated_2024-05.pgn.zst", 20 * 1024 * 1024),
    ("2026-10", "https://database.lichess.org/standard/lichess_db_standard_rated_2026-10.pgn.zst", 20 * 1024 * 1024),
]

RATING_BRACKETS = [
    (0, 1200, "<1200"),
    (1200, 1500, "1200-1499"),
    (1500, 1800, "1500-1799"),
    (1800, 2100, "1800-2099"),
    (2100, 9999, "2100+"),
]

CLK_RE = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")


def rating_bracket(rating: int) -> str:
    for lo, hi, label in RATING_BRACKETS:
        if lo <= rating < hi:
            return label
    return "unknown"


def classify_time_control(event_hdr: str) -> str | None:
    low = event_hdr.lower()
    if "rated" not in low:
        return None
    if "bullet" in low or "ultrabullet" in low:
        return None
    if "rapid" in low:
        return "Rapid"
    if "blitz" in low:
        return "Blitz"
    return None


def parse_clock_seconds(comment: str) -> float | None:
    m = CLK_RE.search(comment)
    if not m:
        return None
    h, mi, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h * 3600.0 + mi * 60.0 + s


def move_category(board: chess.Board, move: chess.Move) -> str:
    piece = board.piece_at(move.from_square)
    p_name = chess.piece_symbol(piece.piece_type).upper() if piece else "?"
    if board.is_castling(move):
        m_type = "castle"
    elif move.promotion is not None:
        m_type = "promo"
    elif board.is_capture(move):
        m_type = "capture"
    else:
        m_type = "quiet"
    return f"{p_name}_{m_type}"


def _build_ssl_context() -> ssl.SSLContext:
    for ca_path in (
        "/etc/ssl/cert.pem",
        "/opt/homebrew/etc/openssl@3/cert.pem",
        "/usr/local/etc/openssl@3/cert.pem",
    ):
        if Path(ca_path).exists():
            return ssl.create_default_context(cafile=ca_path)
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def stream_month_chunk(url: str, byte_budget: int, timeout: int = 60) -> Tuple[bytes, int]:
    req = urllib.request.Request(url, headers={"User-Agent": "ChessEntropyResearch/1.0 (academic)"})
    ctx = _build_ssl_context()
    buf = bytearray()
    downloaded = 0
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        while downloaded < byte_budget:
            to_read = min(262144, byte_budget - downloaded)
            chunk = resp.read(to_read)
            if not chunk:
                break
            buf.extend(chunk)
            downloaded += len(chunk)
    return bytes(buf), downloaded


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    total_downloaded = 0
    month_stats: List[dict] = []

    # Aggregators
    cat_counts: Dict[Tuple[str, str, int], Counter] = defaultdict(Counter)  # (time_ctrl, bracket, ply_bin) -> Counter(cat)
    month_cat_counts: Dict[Tuple[str, str, int], Counter] = defaultdict(Counter)  # (month, bracket, ply_bin) -> Counter(cat)
    fen_counts: Dict[Tuple[str, int, str], Counter] = defaultdict(Counter)  # (bracket, ply, fen4) -> Counter(uci)
    fen_legal_k: Dict[Tuple[str, int, str], int] = {}
    tc_counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)  # (time_ctrl, bracket) -> Counter(cat)

    games_seen = 0
    games_kept = 0
    plies_kept = 0
    plies_skipped_clock = 0

    for month, url, budget in MONTH_TARGETS:
        if total_downloaded >= MAX_TOTAL_BYTES:
            break
        allowed = min(budget, MAX_TOTAL_BYTES - total_downloaded)
        try:
            raw_zst, dl_bytes = stream_month_chunk(url, allowed)
        except Exception as exc:
            month_stats.append({
                "month": month,
                "url": url,
                "downloaded_bytes": 0,
                "status": f"error: {exc}",
            })
            continue

        total_downloaded += dl_bytes
        dctx = zstd.ZstdDecompressor()
        reader = dctx.stream_reader(io.BytesIO(raw_zst))
        text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")

        m_games_seen = 0
        m_games_kept = 0
        m_plies_kept = 0

        while True:
            try:
                game = chess.pgn.read_game(text_stream)
            except Exception:
                break
            if game is None:
                break
            m_games_seen += 1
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

            m_games_kept += 1
            games_kept += 1

            board = game.board()
            node = game
            ply = 0
            while node.variations:
                next_node = node.variations[0]
                move = next_node.move
                ply += 1
                if ply > 80:
                    break

                turn_is_white = board.turn
                elo = w_elo if turn_is_white else b_elo
                bracket = rating_bracket(elo)

                clk = parse_clock_seconds(next_node.comment or "")
                if clk is not None and clk < 30.0:
                    plies_skipped_clock += 1
                    board.push(move)
                    node = next_node
                    continue

                cat = move_category(board, move)
                ply_bin = ((ply - 1) // 5) * 5 + 1  # 1, 6, 11, ..., 76

                cat_counts[(tc_type, bracket, ply_bin)][cat] += 1
                month_cat_counts[(month, bracket, ply_bin)][cat] += 1
                tc_counts[(tc_type, bracket)][cat] += 1

                if ply <= 16:
                    fen_parts = board.fen().split(" ")
                    fen4 = " ".join(fen_parts[:4])
                    key = (bracket, ply, fen4)
                    fen_counts[key][move.uci()] += 1
                    if key not in fen_legal_k:
                        fen_legal_k[key] = board.legal_moves.count()

                plies_kept += 1
                m_plies_kept += 1
                board.push(move)
                node = next_node

        month_stats.append({
            "month": month,
            "url": url,
            "downloaded_bytes": dl_bytes,
            "downloaded_mb": round(dl_bytes / (1024 * 1024), 2),
            "games_seen": m_games_seen,
            "games_kept": m_games_kept,
            "plies_kept": m_plies_kept,
            "status": "ok",
        })
        print(f"[{month}] downloaded={dl_bytes/(1024*1024):.2f} MB, games_kept={m_games_kept}, plies_kept={m_plies_kept}")

    assert total_downloaded < 500 * 1024 * 1024, f"Exceeded 500 MB cap: {total_downloaded}"

    # Build category entropy table across (time_ctrl, bracket, ply_bin)
    cat_rows = []
    excluded_cat_cells = 0
    rng = np.random.default_rng(20261222)
    for (tc_type, bracket, ply_bin), cnt in sorted(cat_counts.items()):
        N = int(sum(cnt.values()))
        if N < N_MIN:
            excluded_cat_cells += 1
            continue
        vals = list(cnt.values())
        est = estimate_all(vals)
        pt, lo, hi = bootstrap_entropy_ci(vals, estimator="grassberger", n_boot=120, rng=rng)
        cat_rows.append({
            "time_control": tc_type,
            "rating_bracket": bracket,
            "ply_bin": ply_bin,
            "N": N,
            "K_obs": int(est["K_obs"]),
            "H_mle": est["mle"],
            "H_mm": est["miller_madow"],
            "H_grassberger": est["grassberger"],
            "H_chao_shen": est["chao_shen"],
            "ci_lo": lo,
            "ci_hi": hi,
        })
    df_cat = pd.DataFrame(cat_rows)
    df_cat.to_csv(DATA_DIR / "stage_d_category_entropy.csv", index=False)

    # Build cross-month category entropy table
    m_rows = []
    for (month, bracket, ply_bin), cnt in sorted(month_cat_counts.items()):
        N = int(sum(cnt.values()))
        if N < N_MIN:
            continue
        vals = list(cnt.values())
        est = estimate_all(vals)
        m_rows.append({
            "month": month,
            "rating_bracket": bracket,
            "ply_bin": ply_bin,
            "N": N,
            "H_mle": est["mle"],
            "H_grassberger": est["grassberger"],
            "H_chao_shen": est["chao_shen"],
        })
    df_month = pd.DataFrame(m_rows)
    df_month.to_csv(DATA_DIR / "stage_d_month_entropy.csv", index=False)

    # Build position-conditioned (FEN) entropy table
    fen_rows = []
    excluded_fen_cells = 0
    for (bracket, ply, fen4), cnt in sorted(fen_counts.items()):
        N = int(sum(cnt.values()))
        if N < N_MIN:
            excluded_fen_cells += 1
            continue
        vals = list(cnt.values())
        est = estimate_all(vals)
        k_legal = max(fen_legal_k.get((bracket, ply, fen4), int(est["K_obs"])), 2)
        h_max = float(np.log2(k_legal))
        fen_rows.append({
            "rating_bracket": bracket,
            "ply": ply,
            "fen4": fen4,
            "N": N,
            "K_legal": k_legal,
            "K_obs": int(est["K_obs"]),
            "H_max": h_max,
            "H_mle": est["mle"],
            "H_grassberger": est["grassberger"],
            "H_chao_shen": est["chao_shen"],
            "H_norm_grassberger": est["grassberger"] / h_max,
        })
    df_fen = pd.DataFrame(fen_rows)
    df_fen.to_csv(DATA_DIR / "stage_d_fen_entropy.csv", index=False)

    # Save raw counts for Stage E equal-N subsampling & estimator stress tests
    serializable_cat = {
        f"{tc}|{br}|{pb}": dict(cnt)
        for (tc, br, pb), cnt in cat_counts.items()
        if sum(cnt.values()) >= N_MIN
    }
    (DATA_DIR / "stage_d_cat_counts.json").write_text(json.dumps(serializable_cat), encoding="utf-8")

    summary = {
        "total_downloaded_bytes": total_downloaded,
        "total_downloaded_mb": round(total_downloaded / (1024 * 1024), 2),
        "cap_mb": round(MAX_TOTAL_BYTES / (1024 * 1024), 2),
        "n_min_threshold": N_MIN,
        "games_seen": games_seen,
        "games_kept": games_kept,
        "plies_kept": plies_kept,
        "plies_skipped_clock_lt_30s": plies_skipped_clock,
        "category_cells_kept": len(df_cat),
        "category_cells_excluded_under_n_min": excluded_cat_cells,
        "fen_cells_kept": len(df_fen),
        "fen_cells_excluded_under_n_min": excluded_fen_cells,
        "months": month_stats,
        "sampling_bias_note": (
            "Lichess monthly .pgn.zst archives are sequential chronological zstd streams; "
            "streaming the first 20 MB per month samples early-month games rather than "
            "uniformly across all days, and multi-year pooling mixes evolving rating distributions."
        ),
    }
    (DATA_DIR / "stage_d_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Stage D complete. Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
