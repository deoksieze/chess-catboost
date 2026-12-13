// Fixed aggregation over directed attacks and defenses between occupied squares.
#include "chess_library/chess.hpp"
#include <algorithm>
#include <array>
#include <cstring>

using namespace chess;

namespace {
constexpr std::array<float, 6> value{1.0f, 3.2f, 3.3f, 5.0f, 9.0f, 0.0f};
constexpr int kColumns = 16;

struct Node {
    Bitboard attackers, guards;
    float stress = 0, cover = 0;
    int sole_guard_duties = 0;
};

struct Side {
    float loose = 0, risk = 0, guard_stress = 0, attacker_cover = 0;
    float guard_excess = 0, king_ring = 0;
};

struct Features {
    Side side[2];
    float moved_risk = 0, max_victim_risk = 0;
};

Features diagram(const Board& board, int landing = -1) {
    std::array<Node, 64> graph{};
    Features result{};
    // Round one: normalize incoming attacking and defending messages per piece.
    for (auto occupied = board.occ(); occupied;) {
        const int square = occupied.pop();
        const Piece piece = board.at(Square(square));
        auto& node = graph[square];
        node.attackers = attacks::attackers(board, ~piece.color(), Square(square));
        node.guards = attacks::attackers(board, piece.color(), Square(square));
        const int a = node.attackers.count(), d = node.guards.count();
        const float total = float(1 + a + d);
        node.stress = a / total;
        node.cover = d / total;
        if (a && d == 1 && piece.type() != PieceType::KING) {
            graph[node.guards.lsb()].sole_guard_duties++;
        }
    }

    // Round two: an attacked target receives stress from its guards and cover
    // from its attackers. Guards with multiple exclusive duties share support.
    for (auto occupied = board.occ(); occupied;) {
        const int square = occupied.pop();
        const Piece piece = board.at(Square(square));
        const auto color = piece.color();
        const auto& node = graph[square];
        auto& side = result.side[color];
        side.guard_excess += std::max(0, node.sole_guard_duties - 1);
        const int a = node.attackers.count(), d = node.guards.count();
        if (!a) continue;
        float attack_cover = 0, guard_stress = 0, support = 0;
        for (auto group = node.attackers; group;) attack_cover += graph[group.pop()].cover;
        for (auto group = node.guards; group;) {
            const auto& guard = graph[group.pop()];
            guard_stress += guard.stress;
            support += (1.0f - guard.stress) / std::max(1, guard.sole_guard_duties);
        }
        const float pressure = (a + attack_cover) / (1.0f + a + attack_cover + support);
        const float material = value[piece.type()];
        const float risk = material * pressure;
        if (!d) side.loose += material;
        side.risk += risk;
        side.attacker_cover += material * attack_cover / a;
        if (d) side.guard_stress += material * guard_stress / d;
        const auto king = board.kingSq(color);
        if (king.index() == square || attacks::king(king).check(square)) side.king_ring += pressure;
        if (landing == square) result.moved_risk = risk;
        if (landing >= 0 && node.attackers.check(landing))
            result.max_victim_risk = std::max(result.max_victim_risk, risk);
    }
    return result;
}
}  // namespace

extern "C" {
struct GraphRow {
    char uci[6];
    std::array<float, kColumns> data;
};

int board_graph_features(const char* fen, GraphRow* output, int capacity) {
    try {
        Board board;
        if (!board.setFen(fen)) return -1;
        Movelist moves;
        movegen::legalmoves(moves, board);
        if (moves.size() > capacity) return -1;
        const Color us = board.sideToMove();
        const auto before = diagram(board);
        const auto& old_us = before.side[us];
        const auto& old_them = before.side[~us];
        for (int i = 0; i < moves.size(); ++i) {
            const auto move = moves[i];
            board.makeMove(move);
            // The library internally represents castling as a king move to its own rook.
            const int landing = move.typeOf() == Move::CASTLING ? board.kingSq(us).index() : move.to().index();
            const auto after = diagram(board, landing);
            board.unmakeMove(move);
            const auto& own = after.side[us];
            const auto& opp = after.side[~us];
            const std::string uci = chess::uci::moveToUci(move);
            std::memcpy(output[i].uci, uci.c_str(), uci.size() + 1);
            output[i].data = {
                own.loose, opp.loose, own.risk, opp.risk,
                own.guard_stress, opp.guard_stress, own.attacker_cover, opp.attacker_cover,
                own.guard_excess, opp.guard_excess, own.king_ring, opp.king_ring,
                after.moved_risk, after.max_victim_risk,
                (opp.loose - own.loose) - (old_them.loose - old_us.loose),
                (opp.risk - own.risk) - (old_them.risk - old_us.risk),
            };
        }
        return moves.size();
    } catch (const std::exception&) {
        return -1;
    }
}
}
