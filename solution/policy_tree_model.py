"""Predict a legal move by reranking a learned shortlist, preserving the tail."""

import numpy as np

from policy_tree import TREE_NAMES, policy_tree_features, stage1_candidates, stage1_scores


CONTEXT = ["root_policy_score", "root_policy_rank", "root_policy_gap", "root_policy_margin"]


def shortlist_matrix(X, scores, order, k):
    selected = order[:k]
    sorted_scores = scores[selected]
    margin = scores[order[0]] - scores[order[1]] if len(order) > 1 else 0.0
    context = np.column_stack((sorted_scores, np.arange(1, len(selected) + 1),
                               sorted_scores[0] - sorted_scores, np.full(len(selected), margin)))
    return np.column_stack((X[selected], context)).astype(np.float32)


def append_branches(matrix, moves, branches):
    extras = np.array([[branches[m][key] for key in TREE_NAMES] for m in moves], dtype=np.float32)
    return np.column_stack((matrix, extras))


def ranked_tree_moves(board, bundle):
    policy = bundle["root"]
    rows = stage1_candidates(board, policy)
    moves = [move for move, _ in rows]
    if not moves:
        raise ValueError("the side to move has no legal moves")
    slots = [f for _, f in rows]
    X = np.array([[f[n] for n in policy["names"]] for f in slots], dtype=np.float32)
    scores = stage1_scores(rows, policy)
    order = np.argsort(-scores, kind="stable")
    k = min(bundle["k"], len(moves))
    shortlist = [moves[i] for i in order[:k]]
    matrix = shortlist_matrix(X, scores, order, k)
    names = policy["names"] + CONTEXT
    if bundle["branches"]:
        features = policy_tree_features(board, shortlist, policy, replies=bundle["replies"])
        matrix = append_branches(matrix, shortlist, features)
        names = names + list(TREE_NAMES)
    graph_names = bundle.get("graph", [])
    if graph_names:
        from graph_features import graph_features
        features = graph_features(board)
        extra = np.array([[features[m][n] for n in graph_names] for m in shortlist], dtype=np.float32)
        matrix = np.column_stack((matrix, extra))
        names = names + graph_names
    if names != bundle["names"]:
        raise ValueError("tree reranker feature schema mismatch")
    revised = bundle["model"].predict(matrix, thread_count=1)
    winning_order = np.argsort(-revised, kind="stable")
    return [shortlist[i] for i in winning_order] + [moves[i] for i in order[k:]]
