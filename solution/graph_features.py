"""Fixed two-round message passing on the pieces, computed before and after each move.

On occupied square v let A be its number of geometric attackers and D its number
of friendly defenders. A slider's ray stops at the first blocker. Pins and check
evasion do not remove edges. Round one assigns stress=A/(1+A+D) and cover=
D/(1+A+D). A defender has one duty per attacked nonking ally it alone protects.

In round two attacks acquire effective strength E=A+sum(cover of each attacker).
Defense gets strength S=sum((1-stress)/max(1,duties) over guards). The target's
pressure is E/(1+E+S), risk is pressure times its pawn value (king value zero).
For each side we pool material of attacked undefended pieces (loose), total risk,
and, over attacked targets, their value times mean guard stress or attacker cover.
An undefended target gets zero guard stress. Guard excess sums max(0,duties-1).
King ring sums pressure on the king and allied pieces on adjacent squares.

us/them are relative to the original mover. Moved risk and maximum victim risk
refer to the moved piece on its destination (king for castling). Both balance
gains are the change in opponent minus own totals. These are geometric features
computed from the board; their predictive weights are learned by the ranker.
"""

import ctypes
import functools
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import chess


ROOT = Path(__file__).resolve().parent
SOURCES = (ROOT / "native/board_graph.cpp", ROOT / "native/chess_library/chess.hpp")
GRAPH_NAMES = (
    "gr_us_loose", "gr_them_loose", "gr_us_risk2", "gr_them_risk2",
    "gr_us_guard_stress", "gr_them_guard_stress", "gr_us_attacker_cover", "gr_them_attacker_cover",
    "gr_us_guard_excess", "gr_them_guard_excess", "gr_us_king_ring", "gr_them_king_ring",
    "gr_moved_risk2", "gr_victim_max_risk2", "gr_loose_balance_gain", "gr_risk_balance_gain",
)


class _Row(ctypes.Structure):
    _fields_ = [("uci", ctypes.c_char * 6), ("data", ctypes.c_float * len(GRAPH_NAMES))]


@functools.lru_cache(maxsize=1)
def _load():
    digest = hashlib.sha256()
    for path in SOURCES:
        digest.update(path.read_bytes())
    directory = ROOT / ".runtime/board_graph"
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / (digest.hexdigest()[:20] + ".so")
    if not library.is_file():
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            result = Path(tmp) / "board_graph.so"
            subprocess.run(["g++", "-std=c++17", "-O3", "-DNDEBUG", "-shared", "-fPIC",
                            str(SOURCES[0]), "-o", str(result)],
                           check=True, env={**os.environ, "TMPDIR": tmp})
            result.replace(library)
    function = ctypes.CDLL(str(library)).board_graph_features
    function.argtypes = [ctypes.c_char_p, ctypes.POINTER(_Row), ctypes.c_int]
    function.restype = ctypes.c_int
    return function


def graph_features(board: chess.Board) -> dict[str, dict[str, float]]:
    """Return one graph feature vector per legal UCI from a standard chess FEN."""
    if type(board) is not chess.Board or board.chess960 or not board.is_valid():
        raise ValueError("graph features require a valid standard chess position")
    rows = (_Row * 256)()
    count = _load()(board.fen().encode("ascii"), rows, len(rows))
    if count < 0:
        raise ValueError(f"Native move generator rejected {board.fen()}")
    result = {row.uci.decode("ascii"): dict(zip(GRAPH_NAMES, row.data)) for row in rows[:count]}
    if result.keys() != {move.uci() for move in board.legal_moves}:
        raise RuntimeError(f"Native and python-chess legal move sets differ for {board.fen()}")
    return result


if __name__ == "__main__":
    _load()
