"""Rank the legal moves of a FEN with the trained two-stage CatBoost policy."""

import argparse
from pathlib import Path

import chess
import joblib

from candidates import ROOT


DEFAULT_MODEL = ROOT / "artifacts/board_tuning/course_model.joblib"


def scores_for_matrix(bundle, matrix):
    return bundle["model"].predict(matrix, thread_count=1)


class Predictor:
    def __init__(self, path=DEFAULT_MODEL):
        self.bundle = joblib.load(path)
        if not self.bundle.get("policy_tree") or self.bundle.get("engine"):
            raise ValueError("expected a two-stage CatBoost model for board features")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def ranked_moves(self, fen):
        from policy_tree_model import ranked_tree_moves

        board = chess.Board(fen)
        if not board.is_valid():
            raise ValueError("invalid standard chess position")
        return ranked_tree_moves(board, self.bundle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fen", help="FEN with the solver to move")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--top", type=int, default=1, help="number of UCI moves to print")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    try:
        moves = Predictor(args.model).ranked_moves(args.fen)
    except ValueError as exc:
        parser.error(str(exc))
    print(" ".join(moves[:args.top]))


if __name__ == "__main__":
    main()
