"""Generate one ordered row per legal move and load labeled position groups."""

import csv
from pathlib import Path

import chess

from chess_features import candidate_rows


ROOT = Path(__file__).resolve().parent


def read_split(split):
    with (ROOT / "data/splits.csv").open(newline="", encoding="utf-8") as source:
        return [row for row in csv.DictReader(source) if row["split"] == split]


def move_rows(board, *, deep=True):
    rows = candidate_rows(board, deep=deep)
    if not rows:
        raise ValueError("the side to move has no legal moves")
    best_score = max(values["heuristic"] for _, values in rows)
    for _, values in rows:
        values["heuristic_gap"] = best_score - values["heuristic"]

    mirror = 0 if board.turn else 56

    def tiebreak(row):
        move = chess.Move.from_uci(row[0])
        return (move.from_square ^ mirror, move.to_square ^ mirror, -(move.promotion or 0))

    return sorted(rows, key=tiebreak)
