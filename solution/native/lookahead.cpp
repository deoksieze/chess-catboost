// Board-derived features for a learned ranker. chess-library supplies legal moves.
#include "chess_library/chess.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

using namespace chess;

namespace {
constexpr int kMate = 30000;
constexpr int kInfinity = 32000;
constexpr int kMateThreeBudget = 256;
constexpr std::array<int, 7> value = {100, 320, 330, 500, 900, 0, 0};

// Incremental material and square bonuses. Phase is fixed at the root so
// every move delta in a line uses the same table.
struct Evaluation {
    int weight[12][64]{};

    explicit Evaluation(const Board& board) {
        const int phase = std::min(24, board.pieces(PieceType::KNIGHT, PieceType::BISHOP).count()
                                        + 2 * board.pieces(PieceType::ROOK).count()
                                        + 4 * board.pieces(PieceType::QUEEN).count());
        for (int color = 0; color < 2; ++color) {
            for (int sq = 0; sq < 64; ++sq) {
                const int file = sq % 8;
                const int rank = color == 0 ? sq / 8 : 7 - sq / 8;
                const int center = 14 - std::abs(2 * file - 7) - std::abs(2 * rank - 7);
                const int side = color == 0 ? 1 : -1;
                const int pawn = 3 * rank + std::max(0, rank - 3) * std::max(0, rank - 3) * 7
                                 + center / 2;
                const int king = ((24 - phase) * center * 4
                               + phase * (-(center + 3 * rank) + (rank == 0 && (file < 3 || file > 5) ? 18 : 0))) / 24;
                const std::array<int, 6> bonus = {pawn, 4 * center, 2 * center,
                                                  2 * rank + (rank == 6 ? 14 : 0), center, king};
                for (int type = 0; type < 6; ++type)
                    weight[color * 6 + type][sq] = side * (value[type] + bonus[type]);
            }
        }
    }

    int position(const Board& board) const {
        int total = 0;
        for (int sq = 0; sq < 64; ++sq) {
            Piece p = board.at(Square(sq));
            if (p != Piece::NONE) total += weight[int(p)][sq];
        }
        return total;
    }

    int delta(const Board& board, Move m) const {
        const Piece moving = board.at(m.from());
        const int src = m.from().index(), dst = m.to().index();
        if (m.typeOf() == Move::CASTLING) {
            const bool kingside = dst > src;
            const int king_to = (src & 56) + (kingside ? 6 : 2);
            const int rook_to = (src & 56) + (kingside ? 5 : 3);
            int rook = board.at(m.to());
            return weight[moving][king_to] - weight[moving][src] + weight[rook][rook_to] - weight[rook][dst];
        }
        Piece landed = m.typeOf() == Move::PROMOTION ? Piece(m.promotionType(), moving.color()) : moving;
        int change = weight[landed][dst] - weight[moving][src];
        const int capture_square = m.typeOf() == Move::ENPASSANT ? dst ^ 8 : dst;
        Piece removed = board.at(Square(capture_square));
        if (removed != Piece::NONE) change -= weight[removed][capture_square];
        return change;
    }
};

int side(const Board& board) { return board.sideToMove() == Color::WHITE ? 1 : -1; }

void order_moves(const Board& board, Movelist& moves) {
    for (auto& m : moves) {
        const int gain = value[board.getCapturing<PieceType>(m)]
                       + (m.typeOf() == Move::PROMOTION ? value[m.promotionType()] : 0);
        m.setScore(8 * gain - (gain ? value[board.at<PieceType>(m.from())] / 8 : 0)
                   + (board.givesCheck(m) != CheckType::NO_CHECK ? 12 : 0));
    }
    std::sort(moves.begin(), moves.end(), [](Move a, Move b) { return a.score() > b.score(); });
}

int negamax(Board& board, const Evaluation& evaluation, int white_score, int depth, int qdepth,
            int alpha, int beta, int ply) {
    const bool check = board.inCheck();
    const int static_score = side(board) * white_score;
    if (depth == 0 && qdepth == 0) {
        if (!movegen::anylegalmoves(board)) return check ? -kMate + ply : 0;
        return board.halfMoveClock() >= 100 || board.isInsufficientMaterial() ? 0 : static_score;
    }
    Movelist moves;
    // At quiet-search nodes retain captures, promotions and all evasions.
    // Generating all moves first also distinguishes a stalemate from a quiet position.
    movegen::legalmoves(moves, board);
    if (moves.empty()) return check ? -kMate + ply : 0;
    if (board.halfMoveClock() >= 100 || board.isInsufficientMaterial()) return 0;
    int best = -kInfinity;
    if (depth == 0 && !check) {
        best = static_score;
        if (best >= beta) return best;
        alpha = std::max(alpha, best);
        Movelist tactical;
        for (auto m : moves)
            if (board.isCapture(m) || m.typeOf() == Move::PROMOTION) tactical.add(m);
        moves = tactical;
    }
    order_moves(board, moves);
    for (const auto m : moves) {
        const int next = white_score + evaluation.delta(board, m);
        board.makeMove(m);
        int score = -negamax(board, evaluation, next, std::max(0, depth - 1),
                             qdepth - (depth == 0), -beta, -alpha, ply + 1);
        board.unmakeMove(m);
        best = std::max(best, score);
        if (best >= beta) break;
        alpha = std::max(alpha, best);
    }
    return best;
}

// Exact mate proofs start from a FEN. Within five plies the same position
// cannot occur three times. A defender who can claim a fifty-move draw can escape.
bool defender_can_claim(Board& board, const Movelist& moves) {
    if (board.halfMoveClock() < 99) return false;
    if (board.halfMoveClock() >= 100) return true;
    for (const auto m : moves) {
        if (board.isCapture(m) || board.at<PieceType>(m.from()) == PieceType::PAWN) continue;
        board.makeMove(m);
        const bool ongoing = movegen::anylegalmoves(board);
        board.unmakeMove(m);
        if (ongoing) return true;
    }
    return false;
}

bool mate_in_one(Board& board) {
    if (board.halfMoveClock() >= 150) return false;
    Movelist moves;
    movegen::legalmoves(moves, board);
    for (const auto m : moves) {
        if (board.givesCheck(m) == CheckType::NO_CHECK) continue;
        board.makeMove(m);
        const bool mate = !movegen::anylegalmoves(board);
        board.unmakeMove(m);
        if (mate) return true;
    }
    return false;
}

enum Proof { unknown = -1, refuted = 0, proven = 1 };

// Solver must supply one move against all subsequent replies. Exhausting the
// probe budget never converts an unexamined line into a proven win or loss.
Proof can_force_in_two(Board& board, int& budget) {
    if (board.halfMoveClock() >= 150) return refuted;
    Movelist moves;
    movegen::legalmoves(moves, board);
    order_moves(board, moves);
    for (const auto m : moves) {
        if (--budget < 0) return unknown;
        board.makeMove(m);
        Movelist replies;
        movegen::legalmoves(replies, board);
        bool works = replies.empty() ? board.inCheck() : !defender_can_claim(board, replies);
        for (const auto reply : replies) {
            if (!works) break;
            if (--budget < 0) {
                board.unmakeMove(m);
                return unknown;
            }
            board.makeMove(reply);
            works = mate_in_one(board);
            board.unmakeMove(reply);
        }
        board.unmakeMove(m);
        if (works) return proven;
    }
    return refuted;
}

struct MateFeatures {
    int within_two;
    int within_three;
    float reply_fraction;
};

MateFeatures mate_features(Board& board) {
    Movelist replies;
    movegen::legalmoves(replies, board);
    if (replies.empty()) {
        const int mate = board.inCheck();
        return {mate, mate, float(mate)};
    }
    if (defender_can_claim(board, replies)) return {0, 0, 0};
    std::vector<Move> unresolved;
    for (const auto m : replies) {
        board.makeMove(m);
        const bool mate = mate_in_one(board);
        board.unmakeMove(m);
        if (!mate) unresolved.push_back(m);
    }
    const float fraction = 1.0f - float(unresolved.size()) / replies.size();
    if (unresolved.empty()) return {1, 1, fraction};
    int budget = kMateThreeBudget;
    for (const auto reply : unresolved) {
        board.makeMove(reply);
        const Proof result = can_force_in_two(board, budget);
        board.unmakeMove(reply);
        if (result != proven) return {0, result, fraction};
    }
    return {0, 1, fraction};
}
}  // namespace

extern "C" {
struct LookaheadRow {
    char uci[6];
    int score, static_score, swing, mate_two, mate_three;
    float mate_reply_fraction;
};

int board_lookahead(const char* fen, LookaheadRow* output, int capacity) {
    try {
        Board board;
        if (!board.setFen(fen)) return -1;
        Movelist moves;
        movegen::legalmoves(moves, board);
        if (moves.size() > capacity) return -1;
        Evaluation evaluation(board);
        int initial = evaluation.position(board);
        const int root_side = side(board);
        for (int i = 0; i < moves.size(); ++i) {
            const auto m = moves[i];
            const int next = initial + evaluation.delta(board, m);
            board.makeMove(m);
            const int score = -negamax(board, evaluation, next, 2, 2, -kInfinity, kInfinity, 1);
            const auto mate = mate_features(board);
            board.unmakeMove(m);
            auto& out = output[i];
            std::string uci = chess::uci::moveToUci(m);
            std::memcpy(out.uci, uci.c_str(), uci.size() + 1);
            out.score = score;
            out.static_score = root_side * next;
            out.swing = score - root_side * initial;
            out.mate_two = mate.within_two;
            out.mate_three = mate.within_three;
            out.mate_reply_fraction = mate.reply_fraction;
        }
        return moves.size();
    } catch (const std::exception&) {
        return -1;
    }
}
}
