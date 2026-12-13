"""Position-only features for ranking legal chess moves (material in pawns)."""

import chess


PIECE_VALUE = (0.0, 1.0, 3.2, 3.3, 5.0, 9.0, 100.0)
CENTER = chess.D4, chess.E4, chess.D5, chess.E5


def _distance_to_center(square):
    return min(chess.square_distance(square, center) for center in CENTER)


CENTER_DISTANCE = tuple(_distance_to_center(square) for square in chess.SQUARES)


def _capture_gain(board, square, color):
    """Approximate SEE for captures on an occupied square, with optional stopping.

    Select the cheapest attacker, unmask sliding pieces behind it, and reject
    defended king captures. Absolute pins and intervening checks are approximated.
    """
    occupied = board.occupied
    attackers = board.attackers_mask(color, square)
    if not attackers:
        return 0.0
    value = PIECE_VALUE[board.piece_type_at(square)]
    gains = []
    piece_sets = (board.pawns, board.knights, board.bishops, board.rooks,
                  board.queens, board.kings)
    while attackers:
        for piece_type, piece_set in enumerate(piece_sets, 1):
            choices = attackers & piece_set
            if choices:
                break
        attacker = choices & -choices
        occupied ^= attacker
        defenders = board.attackers_mask(not color, square, occupied) & occupied
        if piece_type == chess.KING and defenders:
            break
        promotion = piece_type == chess.PAWN and chess.square_rank(square) in (0, 7)
        gains.append(value + (8.0 if promotion else 0.0))
        value = PIECE_VALUE[chess.QUEEN if promotion else piece_type]
        color = not color
        attackers = defenders

    reply = 0.0
    for gain in reversed(gains):
        reply = max(0.0, gain - reply)
    return reply


def _victim(board, move):
    return chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square) or 0


def _material(board, color):
    return sum(PIECE_VALUE[p] * board.pieces_mask(p, color).bit_count()
               for p in range(chess.PAWN, chess.KING))


def _mate_in_one(board):
    for move in board.legal_moves:
        board.push(move)
        try:
            if board.is_check() and not any(board.legal_moves):
                return True
        finally:
            board.pop()
    return False


def _reply_features(board, target, replies, in_check):
    """Explore immediate captures and short forcing lines after a candidate."""
    best_gain = best_other_gain = 0.0
    n_captures = 0
    test_mate = in_check and 0 < len(replies) <= 3
    forces_mate = test_mate
    for reply in replies:
        victim = _victim(board, reply)
        promotion = (PIECE_VALUE[reply.promotion] - 1.0) if reply.promotion else 0.0
        capture = bool(victim or promotion)
        n_captures += bool(victim)
        if not (capture or forces_mate):
            continue
        board.push(reply)
        try:
            if capture:
                gain = PIECE_VALUE[victim] + promotion - _capture_gain(board, reply.to_square, board.turn)
                best_gain = max(best_gain, gain)
                if reply.to_square != target:
                    best_other_gain = max(best_other_gain, gain)
            if forces_mate:
                forces_mate = _mate_in_one(board)
        finally:
            board.pop()
    return {
        "reply_count": len(replies),
        "reply_capture_count": n_captures,
        "reply_best_gain": best_gain,
        "reply_other_gain": best_other_gain,
        "forced_mate_in_two": int(forces_mate),
        "is_stalemate": int(not in_check and not replies),
    }


def candidate_rows(board: chess.Board, *, deep=False) -> list[tuple[str, dict[str, float]]]:
    """Return (UCI, numeric features) pairs in python-chess legal move order.

    Accepts a standard board with the puzzle solver to move. All features can be
    calculated from its FEN alone. The optional deep pass examines legal replies
    and checks for mate in two after checks with at most three evasions. Its
    additional columns require the same mode at training and inference time.
    """
    us = board.turn
    them = not us
    king = board.king(them)
    if king is None:
        raise ValueError("the defending side must have a king")
    king_bit = chess.BB_SQUARES[king]
    ring = chess.BB_KING_ATTACKS[king]
    material_us = _material(board, us)
    material_them = _material(board, them)
    legal = list(board.legal_moves)
    position = {
        "legal_count": len(legal),
        "material_total": material_us + material_them,
        "material_edge": material_us - material_them,
        "side_in_check": int(board.is_check()),
    }
    source_risks = {}
    result = []
    for move in legal:
        src, dst = move.from_square, move.to_square
        piece = board.piece_type_at(src)
        victim = _victim(board, move)
        if src not in source_risks:
            source_risks[src] = 0.0 if piece == chess.KING else _capture_gain(board, src, them)
        promo_gain = PIECE_VALUE[move.promotion] - 1.0 if move.promotion else 0.0
        before_king_dist = chess.square_distance(src, king)
        distance = chess.square_distance(dst, king)
        src_rank = chess.square_rank(src)
        dst_rank = chess.square_rank(dst)
        captured_guard = (board.attacks_mask(dst) & ring).bit_count() if victim and board.piece_type_at(dst) else 0
        dst_bit = chess.BB_SQUARES[dst]
        guarded_before = board.attackers_mask(them, dst).bit_count()
        castle = int(board.is_castling(move))
        board.push(move)
        try:
            checks = board.checkers_mask()
            replies = list(board.legal_moves) if checks or deep else None
            mate = bool(checks) and not replies
            moved_value = PIECE_VALUE[move.promotion or piece]
            attackers = board.attackers_mask(them, dst)
            defenders = board.attackers_mask(us, dst)
            loss = _capture_gain(board, dst, them) if attackers else 0.0
            if checks and not any(r.to_square == dst for r in replies):
                loss = 0.0
            net = PIECE_VALUE[victim] + promo_gain - loss
            reach = board.attacks_mask(dst)
            targets = reach & board.occupied_co[them] & ~board.kings
            best = second = pinned = 0.0
            for square in chess.scan_forward(targets):
                value = PIECE_VALUE[board.piece_type_at(square)]
                if board.is_attacked_by(them, square):
                    value = max(0.0, value - moved_value)
                if value >= best:
                    best, second = value, best
                else:
                    second = max(second, value)
                if board.is_pinned(them, square):
                    pinned = max(pinned, value)
            escapes = sum(
                not board.attackers_mask(us, square, board.occupied ^ king_bit)
                for square in chess.scan_forward(ring & ~board.occupied_co[them])
            )
            heuristic = (net + 0.75 * second + 0.16 * best + 0.16 * source_risks[src]
                         + bool(checks) * (1.25 + 0.55 * best - 0.12 * len(replies or ()))
                         + 0.075 * (before_king_dist - distance)
                         - 0.035 * CENTER_DISTANCE[dst])
            if mate:
                heuristic = 1000.0
            features = {
                **position,
                "piece": piece,
                "captured_piece": victim,
                "promotion": move.promotion or 0,
                "castle": castle,
                "from_file": chess.square_file(src),
                "to_file": chess.square_file(dst),
                "from_rank": src_rank if us else 7 - src_rank,
                "to_rank": dst_rank if us else 7 - dst_rank,
                "move_length": chess.square_distance(src, dst),
                "center_distance": CENTER_DISTANCE[dst],
                "from_king_distance": before_king_dist,
                "to_king_distance": distance,
                "captured_king_guard_squares": captured_guard,
                "source_exchange_risk": source_risks[src],
                "target_attackers_before": guarded_before,
                "target_attackers": attackers.bit_count(),
                "target_defenders": defenders.bit_count(),
                "exchange_loss": loss,
                "exchange_net": net,
                "queen_attacked": int(bool(targets & board.queens)),
                "rook_attacked": int(bool(targets & board.rooks)),
                "targets_attacked": targets.bit_count(),
                "best_threat": best,
                "second_threat": second,
                "pinned_threat": pinned,
                "king_ring_hits": (reach & ring).bit_count(),
                "king_escape_squares": escapes,
                "checkers": checks.bit_count(),
                "discovered_check": int(bool(checks & ~dst_bit)),
                "check_evasions": len(replies) if checks else -1,
                "mate": int(mate),
                "heuristic": heuristic,
            }
            if deep:
                features.update(_reply_features(board, dst, replies, bool(checks)))
            result.append((move.uci(), features))
        finally:
            board.pop()
    return result
