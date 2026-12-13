"""Reproduce the first-move, published-line and forced-mate scores for one model."""

import argparse
import csv
import json
import sys
from functools import lru_cache
from itertools import islice
from pathlib import Path

import chess

from forced_mate import ForcedMateCache, verify_first_move, verify_mate, verify_policy
from mate_certificate import audit_policy
from predict import DEFAULT_MODEL, Predictor


DATA = Path(__file__).resolve().parent / "data" / "board_tuning"


def read_sample(filename, limit):
    with (DATA / filename).open(encoding="utf-8", newline="") as stream:
        rows = list(islice(csv.DictReader(stream), limit))
    if not rows:
        raise ValueError(f"Empty sample in {filename}")
    return rows


def summary(outcomes):
    """Count correct predictions per metric and return fractions in [0, 1]."""
    n = len(outcomes)
    stats = {"n": n}
    for metric in outcomes[0]:
        correct = sum(row[metric] for row in outcomes)
        stats[metric] = {"correct": correct, "rate": correct / n}
    return stats


def lichess_outcome(row, choose):
    board = chess.Board(row["fen"])
    line = row["solution"].split()
    if not line or line[0] != row["target"]:
        raise ValueError(f"Published line and first target disagree for {row['puzzle_id']}")
    for ply, expected in enumerate(line):
        if ply % 2:
            board.push_uci(expected)
            continue
        move = choose(board.fen())
        board.push_uci(move)
        if move != expected:
            mate = board.is_checkmate()
            return {"first_move": ply > 0 or mate, "full_line": mate}
    return {"first_move": True, "full_line": True}


def evaluate_fresh(choose, limit):
    rows = read_sample("fresh.csv", limit)
    outcomes = []
    for i, row in enumerate(rows, 1):
        outcomes.append(lichess_outcome(row, choose))
        if i % 100 == 0:
            print(f"Lichess {i}/{len(rows)}", file=sys.stderr, flush=True)
    return summary(outcomes)


def evaluate_mates(choose, limit):
    def choose_from_board(board):
        return choose(board.fen())

    rows = read_sample("confirm_mates.csv", limit)
    outcomes = []
    by_length = {}
    for i, row in enumerate(rows, 1):
        board = chess.Board(row["fen"])
        moves = int(row["mate_in"])
        cache = ForcedMateCache()
        if (moves > 1 and verify_mate(board, moves - 1, cache=cache).success
                or not verify_mate(board, moves, cache=cache).success):
            raise ValueError(f"Stipulated mate distance was not confirmed for {row['id']}")
        first = verify_first_move(board, moves, choose(board.fen()), cache=cache)
        # The model chooses every attacking move. The verifier tries every legal defense.
        fixed = verify_policy(board, moves, choose_from_board, policy_id="model", cache=cache)
        audit_policy(board, moves, fixed, choose_from_board)
        result = {"first_preserves_mate": first.success, "all_defenses": fixed.success}
        outcomes.append(result)
        by_length.setdefault(moves, []).append(result)
        if i % 10 == 0:
            print(f"Direct mates {i}/{len(rows)}", file=sys.stderr, flush=True)
    return {"overall": summary(outcomes),
            "by_mate_in": {n: summary(results) for n, results in sorted(by_length.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", "--split", choices=("all", "fresh", "mates"), default="all")
    parser.add_argument("--limit", type=int, help="first N puzzles of each selected dataset")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    report = {}
    with Predictor(args.model) as model:
        @lru_cache(maxsize=8192)
        def choose(fen):
            return model.ranked_moves(fen)[0]

        if args.dataset in ("all", "fresh"):
            report["fresh"] = evaluate_fresh(choose, args.limit)
        if args.dataset in ("all", "mates"):
            report["mates"] = evaluate_mates(choose, args.limit)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
