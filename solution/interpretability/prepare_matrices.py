"""Collect matched legal candidates of the frozen models for SHAP and LIME."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

import chess
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from interpretability.baseline import OUT, indexed, static_rows
from candidates import read_split
from graph_features import graph_features
from policy_tree import TREE_NAMES, policy_tree_features, stage1_candidates, stage1_scores
from policy_tree_model import CONTEXT, append_branches, shortlist_matrix, ranked_tree_moves


def sample_ids(rows, seed, size):
    if not 1 <= size <= len(rows):
        raise ValueError(f"Sample size must be between 1 and {len(rows)}")
    ordered = sorted(rows, key=lambda pid: hashlib.sha256(f"{seed}/{pid}".encode()).digest())
    return ordered[:size]


def local_cases(fresh, first, lines, root, tags):
    groups = defaultdict(list)
    for pid, row in fresh.items():
        accepted = int(first[pid]["new_accepted"])
        complete = int(lines[pid]["new"])
        rank = int(root[pid]["stage1_rank"])
        themes = tags[pid]
        if complete and "mateIn2" in themes:
            groups["solved_mate_in_two"].append(pid)
        if (
            complete
            and "fork" in themes
            and "mate" not in themes
            and not int(root[pid]["stage1_accepted"])
        ):
            groups["fork_recovered_by_reranker"].append(pid)
        if not accepted and rank > 5:
            groups["target_outside_top5"].append(pid)
        if not accepted and rank == 1:
            groups["correct_top1_lost_by_reranker"].append(pid)
        if accepted and not complete:
            groups["later_line_failure"].append(pid)
    order = [
        "solved_mate_in_two",
        "fork_recovered_by_reranker",
        "correct_top1_lost_by_reranker",
        "target_outside_top5",
        "later_line_failure",
    ]
    choices = {}
    for name in order:
        group = groups[name]
        middle = np.median([int(fresh[p]["rating"]) for p in group])
        selected = min(group, key=lambda p: (abs(int(fresh[p]["rating"]) - middle), p))
        if selected in choices:
            raise ValueError("Duplicate local case")
        choices[selected] = name
    return choices


def describe(board, bundle, base):
    policy = bundle["root"]
    rows = stage1_candidates(board, policy)
    all_moves = [m for m, _ in rows]
    full = np.asarray([[f[n] for n in policy["names"]] for _, f in rows], dtype=np.float32)
    base_moves, basic = static_rows(board, base["names"])
    if base_moves != all_moves or not np.array_equal(
        basic, full[:, [policy["names"].index(n) for n in base["names"]]]
    ):
        raise ValueError("Static and shared feature calculations disagree")
    if len(full) < 1:
        raise ValueError("Position has no legal moves")
    scores = stage1_scores(rows, policy)
    order = np.argsort(-scores, kind="stable")[: bundle["k"]]
    moves = [all_moves[i] for i in order]
    short = shortlist_matrix(full, scores, order, len(moves))
    branches = policy_tree_features(board, moves, policy, replies=bundle["replies"])
    short = append_branches(short, moves, branches)
    graph = graph_features(board)
    extra = np.array([[graph[m][n] for n in bundle["graph"]] for m in moves], dtype=np.float32)
    head = np.column_stack((short, extra))
    if bundle["names"] != policy["names"] + CONTEXT + list(TREE_NAMES) + bundle["graph"]:
        raise ValueError("Feature order differs from deployed model")
    return (
        all_moves,
        {"base": basic, "s1": full},
        moves,
        {"base": basic[order], "s1": full[order], "s2": head},
    )


def build(global_size, background_size):
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    fresh = indexed(ROOT / "data/board_tuning/fresh.csv")
    first = indexed(ROOT / "artifacts/board_tuning/eval_continuation/fresh_first.csv")
    lines = indexed(ROOT / "artifacts/board_tuning/eval_continuation/fresh_lines_outcomes.csv")
    root = indexed(ROOT / "artifacts/board_tuning/fresh_ablation/predictions.csv")
    with gzip.open(ROOT / "data/board_tuning/source-46172596-fresh-25x100.csv.gz", "rt") as f:
        tags = {r["PuzzleId"]: set(r["Themes"].split()) for r in csv.DictReader(f)}
    train = {r["puzzle_id"]: r for r in read_split("train")}
    if set(fresh) & set(train) or {r["game_id"] for r in train.values()} & {
        r["game_id"] for r in fresh.values()
    }:
        raise ValueError("Train and held-out puzzles overlap")
    chosen_local = local_cases(fresh, first, lines, root, tags)
    chosen_global = sample_ids(fresh, "global-chess-xai-1", global_size)
    chosen_background = sample_ids(train, "background-chess-xai-1", background_size)
    bundle = joblib.load(ROOT / "artifacts/board_tuning/course_model.joblib")
    base = joblib.load(out / "baseline.joblib")
    arrays = defaultdict(list)
    for model_key, part in [("base", base), ("s1", bundle["root"]), ("s2", bundle)]:
        arrays[model_key + "_names"] = part["names"]
    cases = []

    def add(sample, pid, moves, data):
        arrays[sample + "_puzzle_ids"].extend([pid] * len(moves))
        arrays[sample + "_moves"].extend(moves)
        for key, matrix in data.items():
            arrays[key + "_" + sample].extend(matrix)

    for sample, ids in [
        ("global", chosen_global),
        ("local", chosen_local),
        ("background", chosen_background),
    ]:
        for i, pid in enumerate(ids):
            row = (train if sample == "background" else fresh)[pid]
            board = chess.Board(row["fen"])
            all_moves, all_features, short_moves, short_features = describe(board, bundle, base)
            if sample == "background":
                add("s1_training", pid, all_moves, {})
                add("s2_training", pid, short_moves, {})
                for key in ("base", "s1"):
                    arrays[key + "_background"].extend(all_features[key])
                arrays["s2_background"].extend(short_features["s2"])
                continue
            scores = bundle["model"].predict(short_features["s2"], thread_count=1)
            winner = int(np.argmax(scores))
            chosen = short_moves[winner]
            if chosen != first[pid]["new_first"] or short_moves[0] != root[pid]["stage1_first"]:
                raise ValueError(f"Archived prediction disagrees for {pid}")
            if sample == "global":
                add("global", pid, short_moves, short_features)
                add("all_global", pid, all_moves, all_features)
            else:
                if chosen != ranked_tree_moves(board, bundle)[0]:
                    raise ValueError(f"Production entry point disagrees for {pid}")
                add("local_shortlist", pid, short_moves, short_features)
                add(
                    "local",
                    pid,
                    [chosen],
                    {k: v[winner : winner + 1] for k, v in short_features.items()},
                )
                baseline_scores = base["model"].predict(all_features["base"], thread_count=1)
                base_order = np.argsort(-baseline_scores, kind="stable")
                base_moves = [all_moves[j] for j in base_order]
                target = row["target"]
                runner = (
                    short_moves[np.argsort(-scores, kind="stable")[1]] if len(scores) > 1 else ""
                )
                cases.append(
                    dict(
                        puzzle_id=pid,
                        case_type=chosen_local[pid],
                        rating=row["rating"],
                        fen=row["fen"],
                        tags=" ".join(sorted(tags[pid])),
                        predicted_uci=chosen,
                        target_uci=target,
                        predicted_san=board.san(chess.Move.from_uci(chosen)),
                        target_san=board.san(chess.Move.from_uci(target)),
                        runner_up_uci=runner,
                        s1_top=short_moves[0],
                        base_top=base_moves[0],
                        s1_chosen_rank=winner + 1,
                        base_chosen_rank=base_moves.index(chosen) + 1,
                        base_target_rank=base_moves.index(target) + 1,
                        s1_target_rank=root[pid]["stage1_rank"],
                        s2_target_rank=first[pid]["new_rank"],
                        first_accepted=first[pid]["new_accepted"],
                        full_line=lines[pid]["new"],
                    )
                )
            if (i + 1) % 50 == 0:
                print(sample, i + 1, flush=True)
    with (out / "local_cases.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cases[0])
        w.writeheader()
        w.writerows(cases)
    arrays = {key: np.asarray(values) for key, values in arrays.items()}
    if any(not np.isfinite(a).all() for a in arrays.values() if a.dtype.kind == "f"):
        raise ValueError("Non-finite model input")
    np.savez_compressed(out / "matrices.npz", **arrays)
    manifest = dict(
        global_population=len(fresh),
        global_positions=len(chosen_global),
        global_shortlist_rows=len(arrays["global_moves"]),
        global_legal_rows=len(arrays["all_global_moves"]),
        background_positions=len(chosen_background),
        background_legal_rows=len(arrays["s1_training_moves"]),
        background_shortlist_rows=len(arrays["s2_training_moves"]),
        local_positions=list(chosen_local),
        global_seed="global-chess-xai-1",
        background_seed="background-chess-xai-1",
        local_rule="Closest to median rating within each prespecified case category; puzzle ID breaks ties.",
        model_sha256=hashlib.sha256(
            (ROOT / "artifacts/board_tuning/course_model.joblib").read_bytes()
        ).hexdigest(),
    )
    (out / "sample.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--global-size", type=int, default=256)
    p.add_argument("--background-size", type=int, default=256)
    args = p.parse_args()
    build(args.global_size, args.background_size)
