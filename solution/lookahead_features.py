"""Three-ply, board-only minimax features and bounded mate proofs for each move."""

import ctypes
import functools
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import chess


ROOT = Path(__file__).resolve().parent
SOURCES = (ROOT / "native/lookahead.cpp", ROOT / "native/chess_library/chess.hpp")
LOOKAHEAD_NAMES = ("la_score", "la_gap", "la_rank", "la_static", "la_swing",
                   "la_mate2", "la_mate3", "la_mate_reply_fraction")


class _Row(ctypes.Structure):
    _fields_ = [("uci", ctypes.c_char * 6), ("score", ctypes.c_int),
                ("static_score", ctypes.c_int), ("swing", ctypes.c_int),
                ("mate_two", ctypes.c_int), ("mate_three", ctypes.c_int),
                ("mate_reply_fraction", ctypes.c_float)]


@functools.lru_cache(maxsize=1)
def _load():
    digest = hashlib.sha256()
    for path in SOURCES:
        digest.update(path.read_bytes())
    directory = ROOT / ".runtime/lookahead"
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / (digest.hexdigest()[:20] + ".so")
    if not library.is_file():
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            result = Path(tmp) / "lookahead.so"
            subprocess.run(["g++", "-std=c++17", "-O3", "-DNDEBUG", "-shared", "-fPIC",
                            str(SOURCES[0]), "-o", str(result)],
                           check=True, env={**os.environ, "TMPDIR": tmp})
            result.replace(library)
    function = ctypes.CDLL(str(library)).board_lookahead
    function.argtypes = [ctypes.c_char_p, ctypes.POINTER(_Row), ctypes.c_int]
    function.restype = ctypes.c_int
    return function


def lookahead_features(board: chess.Board) -> dict[str, dict[str, float]]:
    """Position-only candidate features. Scores and gaps use pawn units.

    la_mate2 is exact for all legal replies; la_mate3 is 1 (proven), 0
    (refuted) or -1 (budget exhausted). Both allow earlier checkmate.
    """
    if board.chess960 or type(board) is not chess.Board or not board.is_valid():
        raise ValueError("lookahead requires a valid standard chess position")
    rows = (_Row * 256)()
    count = _load()(board.fen().encode("ascii"), rows, len(rows))
    if count < 0:
        raise ValueError(f"Native move generator rejected {board.fen()}")
    items = rows[:count]
    scores = sorted((r.score for r in items), reverse=True)
    ranks = {}
    for rank, score in enumerate(scores, 1):
        ranks.setdefault(score, rank)
    result = {
        row.uci.decode("ascii"): {
            "la_score": row.score / 100, "la_gap": (scores[0] - row.score) / 100,
            "la_rank": float(ranks[row.score]), "la_static": row.static_score / 100,
            "la_swing": row.swing / 100, "la_mate2": float(row.mate_two),
            "la_mate3": float(row.mate_three), "la_mate_reply_fraction": row.mate_reply_fraction,
        } for row in items
    }
    if result.keys() != {move.uci() for move in board.legal_moves}:
        raise RuntimeError(f"Native and python-chess legal move sets differ for {board.fen()}")
    return result


if __name__ == "__main__":
    _load()
