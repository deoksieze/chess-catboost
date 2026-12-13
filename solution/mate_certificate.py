"""Replay certificates from a deterministic mate-in-N policy, without searching."""

import chess


def _termination(board, solver, moves_left):
    if board.is_checkmate():
        return "solver_checkmated" if board.turn == solver else "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient_material"
    if board.is_seventyfive_moves():
        return "seventyfive_moves"
    if board.is_fivefold_repetition():
        return "fivefold_repetition"
    if board.turn != solver:
        if board.can_claim_fifty_moves():
            return "claimable_fifty_moves"
        if board.can_claim_threefold_repetition():
            return "claimable_threefold"
    if moves_left == 0:
        return "move_limit"
    return None


def audit_policy(board, n, result, choose_uci):
    """Validate a policy proof or a legal counterexample and return it as JSON data.

    At solver nodes choose_uci is called on the canonical FEN, without history.
    Draw and terminal checks use the full supplied history. A successful tree maps
    legal UCI moves to children; an empty dictionary represents a defender in mate.
    Counts for a failed strategy refer only to the counterexample path.
    """
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive number of solver moves")
    if type(board) is not chess.Board or board.chess960 or not board.is_valid():
        raise ValueError("a valid standard-chess board is required")
    if not callable(choose_uci):
        raise TypeError("choose_uci must be callable")
    position = board.copy(stack=True)
    solver = position.turn
    stats = {"leaves": 0, "defense_nodes": 0, "defense_edges": 0, "reason": result.reason}

    def policy_move():
        uci = choose_uci(chess.Board(position.fen()))
        if not isinstance(uci, str):
            raise ValueError("policy must return a UCI string")
        return uci

    def replay_tree(proof, left):
        if proof is None or not hasattr(proof, "edges"):
            raise ValueError("missing proof node")
        edges = dict(proof.edges)
        if len(edges) != len(proof.edges):
            raise ValueError("duplicate proof edge")
        stop = _termination(position, solver, left)
        if stop is not None:
            if stop != "checkmate" or edges:
                raise ValueError(f"invalid proof ending: {stop}")
            stats["leaves"] += 1
            return {}
        legal = {move.uci(): move for move in position.legal_moves}
        attacker = position.turn == solver
        if attacker:
            chosen = policy_move()
            if chosen not in legal or edges.keys() != {chosen}:
                raise ValueError("proof must follow the unique legal policy choice")
        else:
            if edges.keys() != legal.keys():
                raise ValueError("proof must include every legal defense")
            stats["defense_nodes"] += 1
            stats["defense_edges"] += len(legal)
        children = {}
        for uci, child in edges.items():
            position.push(legal[uci])
            try:
                children[uci] = replay_tree(child, left - int(attacker))
            finally:
                position.pop()
        return children

    if result.success:
        if result.reason != "checkmate":
            raise ValueError("a successful certificate must end in checkmate")
        tree = replay_tree(result.proof, n)
        node = tree
        for uci in result.line:
            if uci not in node:
                raise ValueError("representative line is outside the proof")
            node = node[uci]
        if node:
            raise ValueError("representative line ends before checkmate")
        return dict(stats, tree=tree)

    if result.proof is not None:
        raise ValueError("a failed policy cannot have a successful proof tree")
    left = n
    for uci in result.line:
        if _termination(position, solver, left) is not None:
            raise ValueError("counterexample continues past a terminal state")
        legal = {move.uci(): move for move in position.legal_moves}
        if uci not in legal:
            raise ValueError(f"illegal counterexample move: {uci!r}")
        if position.turn == solver:
            if uci != policy_move():
                raise ValueError("solver move in counterexample does not match the policy")
            left -= 1
        else:
            stats["defense_nodes"] += 1
            stats["defense_edges"] += 1
        position.push(legal[uci])
    stop = _termination(position, solver, left)
    if stop is None or stop == "checkmate" or stop != result.reason:
        raise ValueError(f"invalid counterexample ending: {stop!r}, claimed {result.reason!r}")
    stats["leaves"] = 1
    return dict(stats, counterline=list(result.line))
