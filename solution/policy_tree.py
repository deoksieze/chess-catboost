"""Look ahead along moves selected by an engine-free first-stage CatBoost policy.

The caller supplies the shortlisted root UCIs. Children and grandchildren are
batched by level. At each opponent node retain the policy's R leading replies,
then take its first continuation for the original side. Only within-position
score margins are used; line values are in pawns or describe chess outcomes.
"""

from dataclasses import dataclass

import chess
import numpy as np

from candidates import move_rows
from chess_features import PIECE_VALUE, _capture_gain, _victim
from predict import scores_for_matrix


TREE_NAMES = (
    "tree_root_mate", "tree_root_draw", "tree_legal_replies", "tree_expanded_replies",
    "tree_reply_margin", "tree_any_reply_mate", "tree_best_reply_exchange",
    "tree_best_reply_capture", "tree_best_reply_check", "tree_selected_reply_check_fraction",
    "tree_selected_reply_exchange_max", "tree_selected_reply_mate2",
    "tree_min_legal_continuations", "tree_min_continuation_margin",
    "tree_continuation_check_fraction", "tree_continuation_mate_fraction",
    "tree_opponent_mate_fraction", "tree_draw_fraction", "tree_continuation_exchange_min",
    "tree_leaf_best_capture_max", "tree_line_material_min", "tree_line_material_mean",
    "tree_line_secure_min", "tree_line_secure_mean", "tree_line_secure_spread",
    "tree_continuation_search_min", "tree_continuation_search_mean", "tree_continuation_mate2_fraction",
)


def _check_bundle(bundle):
    if (bundle.get("engine") or bundle.get("policy_tree") or bundle.get("method") == "direct"
            or any(s.startswith(("engine_", "tree_")) for s in bundle["names"])):
        raise ValueError("the node policy must be a non-recursive, engine-free candidate scorer")


def stage1_candidates(board, bundle):
    """Produce canonical legal rows using exactly the stage-one feature schema."""
    _check_bundle(bundle)
    rows = move_rows(board, deep=bundle["deep"])
    if bundle.get("lookahead"):
        from lookahead_features import lookahead_features
        features = lookahead_features(board)
        for uci, values in rows:
            values.update(features[uci])
    return rows


def stage1_scores(candidates, bundle):
    """Score one or several contiguous position groups in their supplied order."""
    _check_bundle(bundle)
    names = bundle["names"]
    X = np.asarray([[f[n] for n in names] for _, f in candidates], dtype=np.float32)
    return scores_for_matrix(bundle, X)


def _after(board, uci):
    child = board.copy(stack=False)
    child.push_uci(uci)
    return child


def _gain(board, uci):
    move = chess.Move.from_uci(uci)
    promotion = PIECE_VALUE[move.promotion] - 1.0 if move.promotion else 0.0
    return PIECE_VALUE[_victim(board, move)] + promotion


def _outcome(board):
    if not any(board.legal_moves):
        return "mate" if board.is_check() else "draw"
    if board.is_insufficient_material() or board.is_seventyfive_moves():
        return "draw"
    return ""


@dataclass
class _Node:
    legal: int = 0
    outcome: str = ""
    margin: float = 0.0
    mate_exists: float = 0.0
    best_exchange: float = 0.0
    selected: tuple = ()


def _policy_nodes(boards, bundle, retain):
    """Cache identical FENs within the level; batch the model call across boards."""
    nodes, groups = {}, {}
    for key, board in boards.items():
        outcome = _outcome(board)
        if outcome:
            nodes[key] = _Node(outcome=outcome)
        else:
            groups[key] = stage1_candidates(board, bundle)
    if not groups:
        return nodes
    flat = [row for rows in groups.values() for row in rows]
    predictions = stage1_scores(flat, bundle)
    offset = 0
    for key, rows in groups.items():
        scores = predictions[offset:offset+len(rows)]
        order = np.argsort(-scores, kind="stable")
        # A forced move has no runner-up. The legal count records this case.
        margin = float(scores[order[0]] - scores[order[1]]) if len(order) > 1 else 0.0
        nodes[key] = _Node(len(rows), "", margin, max(f["mate"] for _, f in rows),
                           max(f["exchange_net"] for _, f in rows),
                           tuple(rows[i] for i in order[:retain]))
        offset += len(rows)
    return nodes


def _best_immediate_capture(board):
    best = 0.0
    for move in board.generate_legal_captures():
        victim = _victim(board, move)
        promotion = PIECE_VALUE[move.promotion] - 1.0 if move.promotion else 0.0
        board.push(move)
        try:
            best = max(best, PIECE_VALUE[victim] + promotion
                       - _capture_gain(board, move.to_square, board.turn))
        finally:
            board.pop()
    return best


def _aggregate(root_gain, opponent, children, with_search):
    result = dict.fromkeys(TREE_NAMES, 0.0)
    result.update(tree_root_mate=float(opponent.outcome == "mate"),
                  tree_root_draw=float(opponent.outcome == "draw"), tree_legal_replies=opponent.legal,
                  tree_expanded_replies=len(children), tree_reply_margin=opponent.margin,
                  tree_any_reply_mate=opponent.mate_exists, tree_best_reply_exchange=opponent.best_exchange)
    if not children:
        return result

    # Each entry represents one selected defense and the policy's preferred
    # answer. Material changes are always expressed from the root player's side.
    line_material, secure, search = [], [], []
    exchanges, hangs, cont_counts, cont_margins = [], [], [], []
    reply_checks = follow_checks = follow_mates = enemy_mates = draws = follow_mate2 = 0
    for gain, reply, after_reply, node in children:
        reply_checks += bool(reply["checkers"])
        change = root_gain - gain
        cont_counts.append(node.legal)
        cont_margins.append(node.margin)
        hang = exchange = 0.0
        if node.outcome:
            enemy_mates += node.outcome == "mate"
            draws += node.outcome == "draw"
            if with_search:
                search.append(-300 if node.outcome == "mate" else 0)
        else:
            uci, f = node.selected[0]
            leaf = _after(after_reply, uci)
            terminal = _outcome(leaf)
            follow_mates += terminal == "mate"
            draws += terminal == "draw"
            follow_checks += bool(f["checkers"])
            follow_mate2 += f.get("la_mate2", 0)
            change += _gain(after_reply, uci)
            exchange = f["exchange_net"]
            if not terminal:
                hang = f["reply_best_gain"] if "reply_best_gain" in f else _best_immediate_capture(leaf)
            if with_search:
                search.append(0 if terminal == "draw" else f["la_score"])
        exchanges.append(exchange)
        hangs.append(hang)
        line_material.append(change)
        secure.append(change - hang)
    n = len(children)
    first = children[0][1]
    result.update(
        tree_best_reply_capture=children[0][0], tree_best_reply_check=int(bool(first["checkers"])),
        tree_selected_reply_check_fraction=reply_checks/n,
        tree_selected_reply_exchange_max=max(x[1]["exchange_net"] for x in children),
        tree_selected_reply_mate2=max(x[1].get("la_mate2", 0.0) for x in children),
        tree_min_legal_continuations=min(cont_counts), tree_min_continuation_margin=min(cont_margins),
        tree_continuation_check_fraction=follow_checks/n, tree_continuation_mate_fraction=follow_mates/n,
        tree_opponent_mate_fraction=enemy_mates/n, tree_draw_fraction=draws/n,
        tree_continuation_exchange_min=min(exchanges), tree_leaf_best_capture_max=max(hangs),
        tree_line_material_min=min(line_material), tree_line_material_mean=sum(line_material)/n,
        tree_line_secure_min=min(secure), tree_line_secure_mean=sum(secure)/n,
        tree_line_secure_spread=max(secure)-min(secure),
        tree_continuation_search_min=min(search) if search else 0.0,
        tree_continuation_search_mean=sum(search)/n if search else 0.0,
        tree_continuation_mate2_fraction=follow_mate2/n,
    )
    return result


def policy_tree_batch(boards, selected_per_board, inner_bundle, *, replies=2):
    """Return one UCI -> feature-dict mapping per input board, shortlist order preserved.

    FEN transpositions are deduplicated across each minibatch. A group of 8-32
    root boards amortizes CatBoost calls without retaining a large candidate table.
    """
    _check_bundle(inner_bundle)
    if len(boards) != len(selected_per_board) or not isinstance(replies, int) or replies < 1:
        raise ValueError("provide a shortlist per board and a positive reply count")
    roots = []
    first_level = {}
    for board, selected in zip(boards, selected_per_board):
        if len(set(selected)) != len(selected):
            raise ValueError("duplicate shortlisted UCI")
        choices = []
        for uci in selected:
            child = _after(board, uci)
            key = child.fen()
            first_level[key] = child
            choices.append((uci, key, _gain(board, uci)))
        roots.append(choices)
    first = _policy_nodes(first_level, inner_bundle, replies)
    second_level, branches = {}, {}
    for key, node in first.items():
        branch = []
        for uci, features in node.selected:
            grandchild = _after(first_level[key], uci)
            next_key = grandchild.fen()
            second_level[next_key] = grandchild
            branch.append((_gain(first_level[key], uci), features, next_key))
        branches[key] = branch
    second = _policy_nodes(second_level, inner_bundle, 1)
    result = []
    for choices in roots:
        by_move = {}
        for uci, key, root_gain in choices:
            children = [(gain, f, second_level[k], second[k]) for gain, f, k in branches[key]]
            by_move[uci] = _aggregate(root_gain, first[key], children, inner_bundle.get("lookahead", False))
        result.append(by_move)
    return result


def policy_tree_features(board, selected_ucis, inner_bundle, *, replies=2):
    """Single-position interface for a cached, already-loaded first-stage bundle."""
    return policy_tree_batch([board], [selected_ucis], inner_bundle, replies=replies)[0]
