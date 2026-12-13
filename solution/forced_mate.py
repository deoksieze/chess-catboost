"""Exact bounded mate and fixed-policy verification for standard chess.

The solver is the side to move at the root. N counts its moves. Defender
draw claims count as successful defenses, including a claim by announcing a
move. A FEN starts a fresh known history; a supplied move stack is respected.
"""

from dataclasses import dataclass

import chess


@dataclass(frozen=True, slots=True)
class Proof:
    """A checkmate leaf, one chosen solver move, or every legal defender move."""
    edges: tuple = ()


@dataclass(frozen=True, slots=True)
class MateResult:
    success: bool
    line: tuple[str, ...]
    reason: str
    nodes: int
    cache_hits: int
    proof: Proof | None


class ForcedMateCache:
    """Reusable bounded caches. Clearing a full table only discards speedups."""
    def __init__(self, max_entries=30_000):
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.max_entries = max_entries
        self.legal = {}
        self.outcomes = {}
        self.choices = {}

    def put(self, table, key, value):
        if len(table) >= self.max_entries:
            table.clear()
        table[key] = value
        return value


@dataclass(frozen=True, slots=True)
class _Answer:
    success: bool
    reason: str
    line: tuple = ()
    proof: Proof | None = None


_MATE = _Answer(True, "checkmate", proof=Proof())


def _prepend(uci, answer):
    proof = Proof(((uci, answer.proof),)) if answer.success else None
    return _Answer(answer.success, answer.reason, (uci,) + answer.line, proof)


def _potential_checks(board, moves):
    """Superset of all possible checking moves; each still gets tested."""
    us = board.turn
    k = board.king(not us)
    straight = chess.BB_RANK_ATTACKS[k][0] | chess.BB_FILE_ATTACKS[k][0]
    diagonal = chess.BB_DIAG_ATTACKS[k][0]
    rays = ((straight & (board.rooks | board.queens)) |
            (diagonal & (board.bishops | board.queens))) & board.occupied_co[us]
    discoveries = 0
    for slider in chess.scan_forward(rays):
        blockers = chess.between(k, slider) & board.occupied
        if blockers.bit_count() == 1:
            discoveries |= blockers
    # Include all king moves (castling can make a rook give check), all
    # promotions and all en passant moves (two blockers can disappear).
    to_masks = (0, chess.BB_PAWN_ATTACKS[not us][k], chess.BB_KNIGHT_ATTACKS[k],
                diagonal, straight, straight | diagonal, chess.BB_ALL)
    return [m for m in moves if m.promotion or m.to_square == board.ep_square
            or chess.BB_SQUARES[m.from_square] & discoveries
            or chess.BB_SQUARES[m.to_square] & to_masks[board.piece_type_at(m.from_square)]]


def _verify(board, n, choose, policy_id, first, cache):
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive number of solver moves")
    if type(board) is not chess.Board or board.chess960 or not board.is_valid():
        raise ValueError("a valid standard-chess board is required")
    cache = ForcedMateCache() if cache is None else cache
    board = board.copy(stack=True)
    solver = board.turn
    nodes = hits = 0
    # A threefold claim needs at least eight legal plies, including an
    # announced move. For a fresh FEN through #3 there are at most six.
    history = bool(board.move_stack) or n > 3
    root_history = board.root().fen() if history else None
    mode = ("policy", policy_id) if choose is not None else ("exists",)

    def visit(left, forced=None):
        nonlocal hits, nodes
        nodes += 1
        attacker = board.turn == solver
        pos = board._transposition_key()  # Standard repetition identity, python-chess 1.11.2.
        past = (root_history, tuple(board.move_stack)) if history else None
        clock = board.halfmove_clock
        if choose is not None:
            timing = clock, board.fullmove_number  # The policy sees both FEN counters.
        else:
            timing = clock if clock + 2 * left + 2 >= 99 else 0
        key = (mode, solver, pos, timing, past, left, forced)
        answer = cache.outcomes.get(key)
        if answer is not None:
            hits += 1
            return answer

        def done(value):
            return cache.put(cache.outcomes, key, value)

        legal = cache.legal.get(pos)
        if legal is None:
            legal = cache.put(cache.legal, pos, tuple(board.legal_moves))
        if not legal:
            if board.is_check():
                return done(_Answer(False, "solver_checkmated") if attacker else _MATE)
            return done(_Answer(False, "stalemate"))
        if board.is_insufficient_material():
            return done(_Answer(False, "insufficient_material"))
        if clock >= 150:
            return done(_Answer(False, "seventyfive_moves"))
        if history and board.is_fivefold_repetition():
            return done(_Answer(False, "fivefold_repetition"))
        if not attacker and clock >= 99 and board.can_claim_fifty_moves():
            return done(_Answer(False, "claimable_fifty_moves"))
        if not attacker and history and board.can_claim_threefold_repetition():
            return done(_Answer(False, "claimable_threefold"))
        if not left:
            return done(_Answer(False, "move_limit"))

        def child(move):
            board.push(move)
            try:
                return visit(left - int(attacker))
            finally:
                board.pop()

        if attacker:
            if forced is not None or choose is not None:
                if forced is not None:
                    uci = forced
                else:
                    choice_key = (policy_id, pos, clock, board.fullmove_number)
                    uci = cache.choices.get(choice_key)
                    if uci is None:
                        # Give the deterministic policy just the canonical FEN.
                        uci = choose(chess.Board(board.fen()))
                        if not isinstance(uci, str):
                            raise TypeError("choose_move(board) must return a UCI string")
                        cache.put(cache.choices, choice_key, uci)
                try:
                    move = chess.Move.from_uci(uci)
                except ValueError:
                    return done(_Answer(False, "illegal_solver_move", (uci,)))
                if move not in legal:
                    return done(_Answer(False, "illegal_solver_move", (uci,)))
                return done(_prepend(uci, child(move)))

            candidates = _potential_checks(board, legal)
            if left == 1:
                # A nonchecking move cannot mate. Verify the surviving
                # possibilities against python-chess's exact mate predicate.
                for move in candidates:
                    nodes += 1
                    board.push(move)
                    try:
                        if board.is_checkmate():
                            return done(_prepend(move.uci(), _MATE))
                    finally:
                        board.pop()
                # Return a concrete failed legal attempt and its exact reason.
                move = candidates[0] if candidates else legal[0]
                return done(_prepend(move.uci(), child(move)))

            checking = [move for move in candidates if board.gives_check(move)]
            checked = set(checking)
            witness = None
            for move in (*checking, *(m for m in legal if m not in checked)):
                result = child(move)
                if result.success:
                    return done(_prepend(move.uci(), result))
                if witness is None:
                    witness = _prepend(move.uci(), result)
            return done(witness)

        defenses = []
        longest = ()
        for move in legal:
            response = child(move)
            uci = move.uci()
            if not response.success:
                return done(_prepend(uci, response))
            defenses.append((uci, response.proof))
            line = (uci,) + response.line
            if len(line) > len(longest):
                longest = line
        return done(_Answer(True, "checkmate", longest, Proof(tuple(defenses))))

    a = visit(n, first)
    return MateResult(a.success, a.line, a.reason, nodes, hits, a.proof)


def verify_mate(board, n, *, cache=None):
    """Can any solver strategy force checkmate within N solver moves?"""
    return _verify(board, n, None, None, None, cache)


def verify_first_move(board, n, uci, *, cache=None):
    """Does the supplied first move preserve some forced mate within N?"""
    if not isinstance(uci, str):
        raise TypeError("the first move must be a UCI string")
    return _verify(board, n, None, None, uci, cache)


def verify_policy(board, n, choose_move, *, policy_id, cache=None):
    """Does this deterministic FEN-to-UCI policy force mate on every branch?

    choose_move receives a chess.Board for the canonical FEN. Use a distinct,
    hashable policy_id for each policy when sharing a cache.
    """
    if not callable(choose_move):
        raise TypeError("choose_move must be callable")
    hash(policy_id)
    return _verify(board, n, choose_move, policy_id, None, cache)
