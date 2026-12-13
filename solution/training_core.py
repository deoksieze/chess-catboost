"""Training worker. Run train.py for resource-limited execution on a shared VM."""

from dataclasses import dataclass
import csv
import fcntl
import hashlib
from pathlib import Path
import sys
import tempfile

import chess
from catboost import CatBoostRanker, Pool
import joblib
import numpy as np

from board_train_data import BoardGroups, prepare, records
from candidates import ROOT
from graph_features import GRAPH_NAMES, graph_features
from policy_tree import TREE_NAMES, policy_tree_batch, stage1_candidates, stage1_scores
from policy_tree_model import CONTEXT, append_branches, shortlist_matrix


SEED = 21763
K = 5
REPLIES = 2
BATCH = 8
TRAIN_ROOTS = 8000
SPLITS = ("train", "aux_train")


def fold_of(row):
    key = row.get("game_id") or row["puzzle_id"]
    return hashlib.sha256(f"tree-oof-{SEED}/{key}".encode()).digest()[0] % 2


def hard_examples(X, labels, sizes, names):
    """Keep positives, the strongest six moves under each heuristic, and two other moves."""
    keep = labels.copy()
    rng = np.random.default_rng(SEED)
    scores = (X[:, names.index("la_score")], X[:, names.index("heuristic")])
    start = 0
    for size in sizes:
        end = start + size
        chosen = keep[start:end]
        for column in scores:
            order = np.argsort(-column[start:end], kind="stable")
            chosen[order[:6]] = True
        rest = np.flatnonzero(~chosen)
        if len(rest):
            chosen[rng.choice(rest, size=min(2, len(rest)), replace=False)] = True
        start = end
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    return X[keep], labels[keep], np.add.reduceat(keep.astype(np.int32), starts)


def grouped_pool(matrices, labels, sizes):
    counts = np.asarray(sizes)
    group_id = np.repeat(np.arange(len(counts)), counts)
    return Pool(np.concatenate(matrices), np.concatenate(labels).astype(np.int8),
                group_id=group_id, thread_count=1)


def fit_policy(datasets, held_out_fold=None):
    matrices, targets, counts = [], [], []
    names = datasets[0].names
    for data in datasets:
        if data.names != names:
            raise ValueError("Training feature schemas differ")
        selected = np.array([fold_of(r) != held_out_fold for r in data.rows], dtype=bool)
        candidates = np.repeat(selected, data.counts)
        X, y, sizes = hard_examples(data.X[candidates], data.accepted[candidates],
                                    data.counts[selected], names)
        matrices.append(X)
        targets.append(y)
        counts.extend(sizes)
    model = CatBoostRanker(iterations=160, depth=6, learning_rate=.13, l2_leaf_reg=4,
                           random_seed=SEED, loss_function="PairLogit", border_count=64,
                           task_type="CPU", thread_count=1, allow_writing_files=False, verbose=False)
    model.fit(grouped_pool(matrices, targets, counts))
    part = "full" if held_out_fold is None else f"fold{held_out_fold}"
    print(f"First ranker {part}: {len(counts)} positions, {sum(counts)} candidates", flush=True)
    return dict(id=f"tree_policy_{part}", model=model, names=names, engine=False, deep=True,
                method="rank", lookahead=True, training_positions=len(counts))


@dataclass
class Position:
    fen: str
    targets: set
    fold: int


def head_positions():
    positions = []
    parent_folds = {}
    for split in SPLITS:
        roots = records(split)
        parent_folds.update((r["puzzle_id"], fold_of(r)) for r in roots)
        if split == "train":
            roots = roots[:TRAIN_ROOTS]
        for r in roots:
            moves = (r.get("targets") or r["target"]).split()
            positions.append(Position(r["fen"], set(moves), parent_folds[r["puzzle_id"]]))
    with (ROOT / "data/board_tuning/continuation_positions.csv").open(newline="") as stream:
        for child in csv.DictReader(stream):
            if child["split"] != "train":
                continue
            fold = parent_folds[child["parent"]]
            if fold != int(child["fold"]):
                raise ValueError(f"Invalid parent fold for {child['id']}")
            positions.append(Position(child["fen"], set(child["targets"].split()), fold))
    return positions


def head_rows(positions, policy):
    boards = [chess.Board(p.fen) for p in positions]
    matrices, shortlists, labels = [], [], []
    for board, position in zip(boards, positions):
        moves = stage1_candidates(board, policy)
        scores = stage1_scores(moves, policy)
        order = np.argsort(-scores, kind="stable")
        X = np.asarray([[f[n] for n in policy["names"]] for _, f in moves], dtype=np.float32)
        matrices.append(shortlist_matrix(X, scores, order, K))
        selected = [moves[i] for i in order[:K]]
        shortlists.append([uci for uci, _ in selected])
        labels.append(np.asarray([uci in position.targets or bool(row["mate"])
                                  for uci, row in selected], dtype=bool))
    branches = policy_tree_batch(boards, shortlists, policy, replies=REPLIES)
    result = []
    for board, uci, X, branch, y in zip(boards, shortlists, matrices, branches, labels):
        graph = graph_features(board)
        extra = np.asarray([[graph[m][n] for n in GRAPH_NAMES] for m in uci], dtype=np.float32)
        result.append((np.column_stack((append_branches(X, uci, branch), extra)), y))
    return result


def fit_final(positions, folds, full):
    # Each parent and all of its children use the same held-out policy.
    # Restore the original order of roots and continuations before fitting the second ranker.
    groups = [None] * len(positions)
    for fold, policy in enumerate(folds):
        selected = [i for i, p in enumerate(positions) if p.fold == fold]
        for start in range(0, len(selected), BATCH):
            indices = selected[start:start+BATCH]
            features = head_rows([positions[i] for i in indices], policy)
            for i, group in zip(indices, features):
                groups[i] = group
            if start % 200 == 0:
                print(f"Preparing second ranker: fold {fold}, {start}/{len(selected)}", flush=True)
    informative = [(X, y) for X, y in groups if y.any() and not y.all()]
    matrices, labels = zip(*informative)
    pool = grouped_pool(matrices, labels, [len(y) for y in labels])
    model = CatBoostRanker(iterations=200, depth=6, learning_rate=.10, l2_leaf_reg=4.0,
                           random_seed=SEED, loss_function="PairLogit", border_count=64,
                           thread_count=1, verbose=False, allow_writing_files=False)
    model.fit(pool)
    print(f"Second ranker: {len(informative)} informative positions", flush=True)
    names = full["names"] + list(CONTEXT) + list(TREE_NAMES) + list(GRAPH_NAMES)
    return dict(id="k5_branches1_graph1_train_continuations", names=names, model=model,
                root=full, deep=True, engine=False, method="rank", policy_tree=True,
                k=K, replies=REPLIES, branches=True, graph=list(GRAPH_NAMES))


def train(output):
    for split in SPLITS:
        for stage in ("base", "search"):
            prepare(split, stage)
    datasets = [BoardGroups(s) for s in SPLITS]
    folds = [fit_policy(datasets, held_out_fold=fold) for fold in (0, 1)]
    full = fit_policy(datasets)
    del datasets
    bundle = fit_final(head_positions(), folds, full)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        candidate = Path(tmp) / "model.joblib"
        joblib.dump(bundle, candidate, compress=3)
        candidate.replace(output)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    lock = ROOT / ".runtime/training.lock"
    lock.parent.mkdir(exist_ok=True)
    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        train(Path(sys.argv[1]))
