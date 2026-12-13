"""Fit a static-feature PairLogit ranker and compare policies on held-out puzzles."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

import chess
from catboost import CatBoostRanker, Pool
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from board_train_data import records, directory, archive_path, CHUNK
from candidates import move_rows
from policy_tree import stage1_candidates, stage1_scores

OUT = ROOT / "artifacts/interpretability"
SEED = 21763


def static_rows(board, names):
    rows = move_rows(board, deep=False)
    moves = [m for m, _ in rows]
    matrix = np.asarray([[f[key] for key in names] for _, f in rows], dtype=np.float32)
    return moves, matrix


def training_blocks(split, names, use_cache):
    rows = records(split)
    for i in range(0, len(rows), CHUNK):
        part = rows[i : i + CHUNK]
        if use_cache:
            path = archive_path(directory(split, "base"), i)
            with np.load(path) as a:
                if a["ids"].tolist() != [r["puzzle_id"] for r in part]:
                    raise ValueError(f"Training ID mismatch in {path}")
                columns = [a["names"].tolist().index(n) for n in names]
                X = a["X"][:, columns]
                moves, check = static_rows(chess.Board(part[0]["fen"]), names)
                if a["moves"][: len(moves)].tolist() != moves or not np.array_equal(
                    check, X[: len(moves)]
                ):
                    raise ValueError(f"Static feature mismatch in {path}")
                start = 0
                labels = a["accepted"]
                for size in a["counts"]:
                    end = start + size
                    yield X[start:end], labels[start:end]
                    start = end
        else:
            for row in part:
                moves, X = static_rows(chess.Board(row["fen"]), names)
                targets = (row.get("targets") or row["target"]).split()
                y = np.array([m in targets for m in moves]) | (X[:, names.index("mate")] == 1)
                yield X, y


def fit(use_cache):
    names = list(move_rows(chess.Board(), deep=False)[0][1])
    matrices, targets, counts, split_counts = [], [], [], {}
    for split in ("train", "aux_train"):
        rng = np.random.default_rng(SEED)
        position_count = 0
        for matrix, labels in training_blocks(split, names, use_cache):
            if not labels.any():
                raise ValueError("Missing positive move")
            keep = labels.copy()
            order = np.argsort(-matrix[:, names.index("heuristic")], kind="stable")
            keep[order[:6]] = True
            others = np.flatnonzero(~keep)
            if len(others):
                keep[rng.choice(others, size=min(2, len(others)), replace=False)] = True
            matrices.append(matrix[keep])
            targets.append(labels[keep])
            counts.append(int(keep.sum()))
            position_count += 1
        split_counts[split] = position_count
    model = CatBoostRanker(
        iterations=160,
        depth=6,
        learning_rate=0.13,
        l2_leaf_reg=4,
        random_seed=SEED,
        loss_function="PairLogit",
        border_count=64,
        task_type="CPU",
        thread_count=1,
        allow_writing_files=False,
        verbose=False,
    )
    pool = Pool(
        np.concatenate(matrices),
        np.concatenate(targets).astype("int8"),
        group_id=np.repeat(np.arange(len(counts)), counts),
        feature_names=names,
        thread_count=1,
    )
    model.fit(pool)
    bundle = dict(
        id="static37",
        model=model,
        names=names,
        deep=False,
        method="rank",
        engine=False,
        training_groups=split_counts,
        training_candidates=sum(counts),
    )
    joblib.dump(bundle, OUT / "baseline.joblib", compress=3)
    print(
        len(names), "features;", split_counts, "positions;", sum(counts), "candidates", flush=True
    )


def rank_static(board, bundle):
    moves, matrix = static_rows(board, bundle["names"])
    scores = bundle["model"].predict(matrix, thread_count=1)
    return [moves[i] for i in np.argsort(-scores, kind="stable")]


def rank_stage1(board, bundle):
    rows = stage1_candidates(board, bundle)
    scores = stage1_scores(rows, bundle)
    return [rows[i][0] for i in np.argsort(-scores, kind="stable")]


def indexed(path):
    with path.open(newline="") as stream:
        return {r["puzzle_id"]: r for r in csv.DictReader(stream)}


def source_blocks(puzzle_ids):
    path = ROOT / "data/board_tuning/source-46172596-fresh-25x100.csv.gz"
    with gzip.open(path, "rt", newline="") as source:
        raw = list(csv.DictReader(source))
    if len(raw) != 2500:
        raise ValueError("Expected the 25 original 100-row fresh blocks")
    by_id = {row["PuzzleId"]: i // 100 for i, row in enumerate(raw)}
    return np.array([by_id[pid] for pid in puzzle_ids], dtype=int)


def paired(a, b, blocks):
    # Resample original source blocks together and preserve pairing within puzzles.
    delta = np.asarray(a, dtype=int) - np.asarray(b, dtype=int)
    totals = np.bincount(blocks, weights=delta)
    sizes = np.bincount(blocks)
    draws = np.random.default_rng(SEED).integers(len(totals), size=(20000, len(totals)))
    rates = 100 * totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return dict(
        gained=int((delta == 1).sum()),
        lost=int((delta == -1).sum()),
        difference_pp=100 * float(delta.mean()),
        ci95_pp=np.quantile(rates, [0.025, 0.975]).tolist(),
    )


def evaluate():
    base = joblib.load(OUT / "baseline.joblib")
    s1 = joblib.load(ROOT / "artifacts/board_tuning/course_model.joblib")["root"]
    fresh = indexed(ROOT / "data/board_tuning/fresh.csv")
    final = indexed(ROOT / "artifacts/board_tuning/eval_continuation/fresh_first.csv")
    lines = indexed(ROOT / "artifacts/board_tuning/eval_continuation/fresh_lines_outcomes.csv")
    ablation = indexed(ROOT / "artifacts/board_tuning/fresh_ablation/predictions.csv")
    if not fresh.keys() == final.keys() == lines.keys() == ablation.keys():
        raise ValueError("Inconsistent held-out cohorts")
    output = []
    for pid, row in fresh.items():
        result = {"puzzle_id": pid}
        board = chess.Board(row["fen"])
        line = row["solution"].split()
        playing = {"base", "s1"}
        for ply in range(0, len(line), 2):
            for key, ranker, bundle in [("base", rank_static, base), ("s1", rank_stage1, s1)]:
                if key not in playing:
                    continue
                ranked = ranker(board, bundle)
                chosen = ranked[0]
                correct = chosen == line[ply]
                alternate_mate = False
                if not correct:
                    board.push_uci(chosen)
                    alternate_mate = board.is_checkmate()
                    board.pop()
                accepted = correct or alternate_mate
                if ply == 0:
                    result.update(
                        {
                            key + "_move": chosen,
                            key + "_rank": ranked.index(line[0]) + 1,
                            key + "_first": int(accepted),
                        }
                    )
                if not correct or ply + 2 >= len(line):
                    result[key + "_line"] = int(accepted)
                    playing.remove(key)
            if not playing:
                break
            board.push_uci(line[ply])
            board.push_uci(line[ply + 1])
        if (result["s1_move"], result["s1_rank"]) != (
            ablation[pid]["stage1_first"],
            int(ablation[pid]["stage1_rank"]),
        ):
            raise ValueError(f"Stage-one replay mismatch at {pid}")
        result.update(
            s2_move=final[pid]["new_first"],
            s2_rank=int(final[pid]["new_rank"]),
            s2_first=int(final[pid]["new_accepted"]),
            s2_line=int(lines[pid]["new"]),
        )
        output.append(result)
    with (OUT / "model_predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=output[0])
        w.writeheader()
        w.writerows(output)
    metrics = dict(
        positions=len(output),
        features={"base": len(base["names"]), "s1": len(s1["names"]), "s2": 99},
        baseline_training=base["training_groups"],
        baseline_training_candidates=base["training_candidates"],
    )
    for key in ("base", "s1", "s2"):
        metrics[key] = {col: sum(r[key + "_" + col] for r in output) for col in ("first", "line")}
        metrics[key]["exact_first"] = sum(r[key + "_rank"] == 1 for r in output)
        metrics[key]["exact_top5"] = sum(r[key + "_rank"] <= 5 for r in output)
    blocks = source_blocks([r["puzzle_id"] for r in output])
    metrics["interval"] = (
        "paired percentile bootstrap over 25 source blocks; 20000 draws; seed 21763"
    )
    for first, second in [("s2", "base"), ("s1", "base"), ("s2", "s1")]:
        metrics[first + "_minus_" + second] = {
            col: paired(
                [r[first + "_" + col] for r in output],
                [r[second + "_" + col] for r in output],
                blocks,
            )
            for col in ("first", "line")
        }
    (OUT / "model_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "evaluate", "predict"])
    p.add_argument(
        "--use-training-cache", action="store_true", help="reuse original verified candidate caches"
    )
    p.add_argument("--fen", help="position with solver to move for predict")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "fit":
        fit(args.use_training_cache)
    elif args.stage == "evaluate":
        evaluate()
    else:
        if not args.fen:
            p.error("predict requires --fen")
        print(rank_static(chess.Board(args.fen), joblib.load(OUT / "baseline.joblib"))[0])
